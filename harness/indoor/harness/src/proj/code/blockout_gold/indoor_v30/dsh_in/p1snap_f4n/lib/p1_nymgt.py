"""Nymeria GT adapter for the P1 human layer (local_p1): datasets with their own GT get their own route (use GT when available).
Called from p1_l4.py when gt_table.route(sid) says so (Nymeria only).  Three people kinds:
  A. second participant (two-participant acts, Loc40 / Loc49): XSens GROUND TRUTH from the start package (nym_pt2.py, drift-locked to her own
     Aria MPS head) -> kept exactly (L4 floor shift NOT applied; the old L4 GT test looked for 'ground-truth' and missed 'GROUND TRUTH').
  B. observer (Aria glasses, MPS head trajectory = GT position, no suit): body pose = PromptHMR (start package), position = GT head.
     L4 now (1) never moves the head off the GT head; (2) stature: one per-track scale about the head joint (median over frames that put
     the lowest sole on the floor under it, clipped 0.85-1.15) instead of shifting the whole body; (3) gaps: frames where the GT observer
     head is in the image, in front of the scan / MPS geometry (mesh depth) and no PHMR body exists get the nearest PHMR pose (<= 2.0 s
     away) re-anchored to the GT head and turned by the GT head yaw change ("held pose") -> no flicker while the observer is in view.
  C. wearer (head-recording participant, XSens suit = GROUND TRUTH full body; nym_wearer.py head-locks it to the MPS camera):
     13 rigid limb parts per frame (upper arm / forearm / hand, thigh / shin / foot, torso) as dynamic objects, only on frames where the
     part is in the image and >= 0.12 m from the camera centre; category 'hand' for arms / hands, 'wearer_body' for legs / torso
     (neither is in the referee depth -> not scored in err_c, same as ADT p1_hands).  Replaces the photo-estimated p1_hands.py hands.
usage (library): build(sid, H, floor_at) -> (H_out, wearer_objs, report)"""
import os, json, numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from tcommon import *

WK = f"{P}/data/indoor_v30/nymeria_work"; NG = f"{OUT}/_nymgt"
FEET = (7, 8, 10, 11)
# (name, seg_a, seg_b or None, width, depth, category)
PARTS = [("upperarm_L", 12, 13, 0.09, 0.09, "hand"), ("forearm_L", 13, 14, 0.07, 0.07, "hand"), ("hand_L", 14, None, 0.09, 0.03, "hand"),
         ("upperarm_R", 8, 9, 0.09, 0.09, "hand"), ("forearm_R", 9, 10, 0.07, 0.07, "hand"), ("hand_R", 10, None, 0.09, 0.03, "hand"),
         ("thigh_L", 19, 20, 0.14, 0.14, "wearer_body"), ("shin_L", 20, 21, 0.10, 0.10, "wearer_body"), ("foot_L", 21, 22, 0.10, 0.07, "wearer_body"),
         ("thigh_R", 15, 16, 0.14, 0.14, "wearer_body"), ("shin_R", 16, 17, 0.10, 0.10, "wearer_body"), ("foot_R", 17, 18, 0.10, 0.07, "wearer_body"),
         ("torso", 0, 5, 0.34, 0.22, "wearer_body")]
HAND_LEN, TOE_EXT = 0.18, 0.05


def seg_info(sid):
    return jload(f"{WK}/segs/{sid}/seg.json"), jload(f"{WK}/segs/{sid}/cameras.json")


def avail(sid):
    """GT sources present for this segment (gt_table uses it)"""
    try:
        seq = seg_info(sid)[0]["seq"]
    except Exception:
        return {}
    wf = f"{NG}/{seq}/wearer_body.npz"; cov = 0.0
    if os.path.exists(wf):          # the XSens take starts 1-5 min after the Aria recording -> early windows have no wearer GT
        tr = jload(f"{NG}/{seq}/wearer_align.json")["t_range"]; ft = np.array([f["t_device_s"] for f in seg_info(sid)[1]["frames"]])
        cov = float(((ft > tr[0]) & (ft < tr[1])).mean())
    return dict(seq=seq, wearer=cov >= 0.5, wearer_cover=round(cov, 3), observer=os.path.exists(f"{WK}/raw/{seq}/observer_head.npz"),
                pt2=os.path.exists(f"{WK}/raw/{seq}/pt2_body.npz"))


def frame_times(sid):
    seg, cmw = seg_info(sid); cm = cams(sid)
    assert len(cmw["frames"]) == len(cm["frames"]), "P1 / nymeria_work frame count differs"
    return np.array([f["t_device_s"] for f in cmw["frames"]]), cm


def _proj_ok(X, K, w2c, W, H, near=0.12):
    pc = X @ w2c[:3, :3].T + w2c[:3, 3]
    if (np.linalg.norm(pc, axis=1) < near).any() or (pc[:, 2] < 0.05).all():
        return False
    z = np.maximum(pc[:, 2], 1e-3); u = pc[:, 0] / z * K[0, 0] + K[0, 2]; v = pc[:, 1] / z * K[1, 1] + K[1, 2]
    return bool(((pc[:, 2] > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)).any())


def corners(c, R, s):
    return c + (np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)]) * s) @ R.T


def wearer(sid, seq):
    z = np.load(f"{NG}/{seq}/wearer_body.npz"); tw, S, Q = z["t"], z["S"].astype(float), z["Q"].astype(float)
    ft, cm = frame_times(sid); W, H = cm["width"], cm["height"]; N = len(ft)
    ok = (ft > tw[0]) & (ft < tw[-1])
    Sf = np.stack([[np.interp(ft, tw, S[:, s, k]) for k in range(3)] for s in range(23)]).transpose(2, 0, 1)   # (N,23,3)
    Rf = np.zeros((N, 23, 3, 3))
    for s in range(23):
        Rf[:, s] = Slerp(tw, Rot.from_quat(Q[:, s]))(np.clip(ft, tw[0], tw[-1])).as_matrix()
    geo = {}
    for name, a, b, wd, dp, cat in PARTS:
        A = Sf[:, a]
        if name.startswith("hand"):
            fa = a - 1; dfo = Sf[:, a] - Sf[:, fa]; dfo /= np.linalg.norm(dfo, axis=1, keepdims=True) + 1e-9
            d = np.einsum("nij,nkj,nk->ni", Rf[:, a], Rf[:, fa], dfo); B = A + d * HAND_LEN
        elif name == "torso":
            B = Sf[:, b]
        else:
            B = Sf[:, b]
            if name.startswith("foot"):
                B = B + (B - A) / (np.linalg.norm(B - A, axis=1, keepdims=True) + 1e-9) * TOE_EXT
        geo[name] = (A, B)
    objs = []; rep = {}
    for name, a, b, wd, dp, cat in PARTS:
        A, B = geo[name]; L = float(np.median(np.linalg.norm(B - A, axis=1)[ok])) if ok.any() else 0.2
        if name == "torso":
            L = max(0.2, L - 0.12)          # stop below the neck / chin (the camera sits ~0.1 m in front of the face)
        sz = [L, wd, dp]; boxes = []
        for f in np.nonzero(ok)[0]:
            ax = B[f] - A[f]; l = np.linalg.norm(ax)
            if l < 0.03: continue
            x = ax / l
            if name == "torso":
                lat = Sf[f, 11] - Sf[f, 7]; y = lat - x * (lat @ x)
            elif name.startswith(("hand", "foot")):
                y = Rf[f, a][:, 1] - x * (Rf[f, a][:, 1] @ x)          # segment lateral axis -> palm / sole faces the right way
            else:
                y = np.cross([0, 0, 1.0], x)
            if np.linalg.norm(y) < 1e-3: y = np.cross([1.0, 0, 0], x)
            y = y / np.linalg.norm(y); zz = np.cross(x, y); R = np.c_[x, y, zz]
            c = A[f] + x * (L / 2)
            Kf = np.array(cm["frames"][f]["K"]); w2c = np.linalg.inv(np.array(cm["frames"][f]["c2w"]))
            if not _proj_ok(corners(c, R, np.array(sz)), Kf, w2c, W, H): continue
            boxes.append(dict(frame=int(f), center=np.round(c, 4).tolist(), size=sz, R=np.round(R, 5).tolist()))
        rep[name] = len(boxes)
        if boxes:
            objs.append(dict(id=f"wearer_{name}", category=cat, kind="dynamic", layer="human", boxes=boxes,
                             lparts=[dict(shape="box", center=[0, 0, 0], size=sz, R=np.eye(3).tolist(), role=name)], lparts_size=sz,
                             is_gt=True, wearer=True,
                             provenance=dict(src=f"GROUND TRUTH: Nymeria XSens body_motion of the wearer ({seq}), head-locked to the MPS camera (nym_wearer.py)")))
    # feet vs the start floor (sanity of the head-locked vertical)
    return objs, dict(parts_frames=rep, n_frames_in_range=int(ok.sum())), (ft, Sf, ok)


def observer_fix(sid, seq, h, floor_at, ft, cm, dt_img=None):
    o = np.load(f"{WK}/raw/{seq}/observer_head.npz"); ot, op, oR = o["t"], o["p"], o["R"]
    ts = f"{WK}/raw/{seq}/tsync.json"; dt = float(jload(ts).get("obs_dt", 0.0)) if os.path.exists(ts) else (dt_img or 0.0)
    W, H = cm["width"], cm["height"]; N = len(ft)

    def head(f):
        t = ft[f] + dt; i = int(np.clip(np.searchsorted(ot, t), 1, len(ot) - 1))
        p = np.array([np.interp(t, ot, op[:, k]) for k in range(3)]); R = oR[i]; fw = R[:, 2].copy(); fw[2] = 0; n = np.linalg.norm(fw)
        return (p - 0.08 * fw / n if n > 1e-6 else p), (np.arctan2(fw[1], fw[0]) if n > 1e-6 else 0.0)

    P = h["poses"]; key = lambda f: str(f) if str(f) in P else f
    have = sorted(int(b["frame"]) for b in h["boxes"])
    # (1) head on GT head (translation), (2) stature scale about the head
    sc = []
    for f in have:
        J = np.array(P[key(f)], float); hp, _ = head(f); J = J + (hp - J[15]); P[key(f)] = J.tolist()
        hz = J[15, 2]; sole = J[list(FEET), 2].min() - 0.02; fz = floor_at(J[0, :2])
        if hz - sole > 1.2 and J[0, 2] - fz > 0.75: sc.append((hz - fz) / (hz - sole))     # standing frames only (seated: legs not vertical)
    s = float(np.clip(np.median(sc), 0.85, 1.15)) if len(sc) >= 5 else 1.0
    for f in have:
        J = np.array(P[key(f)], float); J = J[15] + (J - J[15]) * s; P[key(f)] = J.tolist()
    # (3) held-pose gap fill while the GT head is in view and not hidden behind the static geometry
    D = None
    md = f"{sd(sid)}/obj_work/mesh_depth.npz"
    if os.path.exists(md): D = np.load(md)["d"]
    added = []
    bx = {int(b["frame"]): b for b in h["boxes"]}
    for f in range(N):
        if f in bx or not have: continue
        near = min(have, key=lambda g: abs(g - f))
        if abs(ft[near] - ft[f]) > 2.0: continue
        hp, yaw = head(f); K = np.array(cm["frames"][f]["K"]); w2c = np.linalg.inv(np.array(cm["frames"][f]["c2w"]))
        pc = w2c[:3, :3] @ hp + w2c[:3, 3]
        if pc[2] < 0.3: continue
        u, v = pc[0] / pc[2] * K[0, 0] + K[0, 2], pc[1] / pc[2] * K[1, 1] + K[1, 2]
        chest = w2c[:3, :3] @ (hp - [0, 0, 0.45]) + w2c[:3, 3]
        cu, cv_ = (chest[0] / chest[2] * K[0, 0] + K[0, 2], chest[1] / chest[2] * K[1, 1] + K[1, 2]) if chest[2] > 0.3 else (-1, -1)
        vis = [(x, y, z_) for x, y, z_ in ((u, v, pc[2]), (cu, cv_, chest[2])) if 0 <= x < W and 0 <= y < H]
        if not vis: continue
        if D is not None and all(0.2 < D[f][int(y), int(x)] < z_ - 0.3 for x, y, z_ in vis): continue    # behind a wall
        _, yaw0 = head(near); dy = yaw - yaw0; Rz = np.array([[np.cos(dy), -np.sin(dy), 0], [np.sin(dy), np.cos(dy), 0], [0, 0, 1]])
        J0 = np.array(P[key(near)], float); J = (J0 - J0[15]) @ Rz.T + hp
        b0 = bx[near]; c0 = np.asarray(b0["center"], float); R0 = np.asarray(b0.get("R", np.eye(3)), float)
        c = (c0 - J0[15]) @ Rz.T + hp
        added.append(dict(frame=f, center=c.tolist(), size=list(b0["size"]), R=(Rz @ R0).tolist(), held_from=near)); P[str(f)] = J.tolist()
    # boxes follow the joints of the kept frames
    for f in have:
        J = np.array(P[key(f)], float); b = bx[f]; c = np.asarray(b["center"], float)
        lo = J[:, 2].min() - 0.05; hi = J[15, 2] + 0.12
        b["center"] = [float(J[0, 0]), float(J[0, 1]), float((lo + hi) / 2)]; b["size"] = [b["size"][0], b["size"][1], float(hi - lo)]
    h["boxes"] = sorted(h["boxes"] + added, key=lambda b: b["frame"]); h["poses"] = P
    h["fixed_by"] = "local_p1 Nymeria GT adapter: observer head = MPS GT, stature scale, held-pose gap fill"
    h["provenance"] = "estimated pose, position from observer MPS head trajectory (GT)"
    return dict(id=h["id"], stature_scale=round(s, 3), n_scale_frames=len(sc), n_pose=len(have), gap_filled=len(added))


def build(sid, H, floor_at):
    av = avail(sid); seq = av.get("seq"); rep = dict(avail=av, people=[])
    ft, cm = frame_times(sid)
    OS = obs_sync(sid) if av.get("observer") else dict(score=0, dt=0, hits=0, n=0); rep["obs_sync"] = OS
    # observer not flagged by the start chain (its observer_head.npz came later: Loc28 / 36 / 38): the track whose head joint stays
    # within 0.7 m (median, >= 3 frames) of the GT observer head is the observer
    if av.get("observer") and not any(str(h.get("is_observer")) == "True" for h in H):
        hb, why = find_observer(sid, H, ft, cm)
        if hb is not None:
            hb["is_observer"] = "True"; rep["observer_identified"] = dict(id=hb["id"], **why)
    for h in H:
        isgt = str(h.get("is_gt")) == "True" or "ground truth" in str(h.get("provenance", "")).lower()
        if isgt:
            h["gt_locked"] = True; rep["people"].append(dict(id=h["id"], route="GT XSens (kept)")); continue
        if str(h.get("is_observer")) == "True" and av.get("observer") and OS["score"] < 0.4:
            rep["people"].append(dict(id=h["id"], route=f"observer GT REJECTED by image check ({OS['hits']}/{OS['n']} head-in-mask) -> estimated")); continue
        if str(h.get("is_observer")) == "True" and av.get("observer"):
            r = observer_fix(sid, seq, h, floor_at, ft, cm, OS["dt"]); r["route"] = "observer: MPS GT head + estimated SMPL"; h["gt_anchor"] = "observer_head"
            rep["people"].append(r); continue
        rep["people"].append(dict(id=h["id"], route="estimated (L4 feet-on-floor)"))
    W_ = []
    if av.get("wearer"):
        W_, wr, (ft_, Sf, ok) = wearer(sid, seq); rep["wearer"] = wr
        if ok.any():
            gaps = [Sf[f][[17, 21], 2].min() - floor_at(Sf[f, 0, :2]) for f in np.nonzero(ok)[0]]
            rep["wearer"]["foot_floor_gap_m"] = dict(median=round(float(np.median(gaps)), 3), p10=round(float(np.percentile(gaps, 10)), 3),
                                                     p90=round(float(np.percentile(gaps, 90)), 3))
    return H, W_, rep


def finalize_wearer(sid, WEAR):
    """photo-consistency gate for the wearer's ARMS (finding: the XSens arm chain is anatomically plausible relative to the camera
    -- shoulders 0.26 m below / 0.15 m to the sides, C1 0.09 m below -- but in the egocentric picture the forearms / hands land 10-20 cm off
    the photo arms; no time shift (+-8 s) or constant offset fixes it, so it is the suit's arm accuracy).  Per frame and side: the XSens
    upper arm + forearm + hand are kept when >= 30 % of their projected silhouette lies on photo person pixels (M2F); otherwise they are
    dropped for that frame and the photo-estimated hand (p1_hands.py: mask + apparent width) is used if it exists.  Legs / feet / torso stay
    XSens (not checkable from the picture; feet-floor gap is reported)."""
    import cv2, p1_hands
    cm = cams(sid); N = len(cm["frames"]); W, H = cm["width"], cm["height"]
    pan = np.load(f"{sd(sid)}/obj_work/pan.npz")["pan"]; segs = jload(f"{sd(sid)}/obj_work/pan_segments.json")
    PM = [np.isin(pan[f], [s_["id"] for s_ in segs[f] if s_["label"] == 0]) for f in range(N)]
    KW = [(np.array(f["K"]), np.linalg.inv(np.array(f["c2w"]))) for f in cm["frames"]]
    arm = {"L": [o for o in WEAR if o["id"] in ("wearer_upperarm_L", "wearer_forearm_L", "wearer_hand_L")],
           "R": [o for o in WEAR if o["id"] in ("wearer_upperarm_R", "wearer_forearm_R", "wearer_hand_R")]}
    keep = {"L": set(), "R": set()}; tried = {"L": 0, "R": 0}
    for side, objs in arm.items():
        frs = sorted({int(b["frame"]) for o in objs for b in o["boxes"]})
        for f in frs:
            K, w2c = KW[f]; m = np.zeros((H, W), np.uint8)
            for o in objs:
                for b in o["boxes"]:
                    if int(b["frame"]) != f: continue
                    X = corners(np.asarray(b["center"]), np.asarray(b["R"]), np.asarray(b["size"])); pc = X @ w2c[:3, :3].T + w2c[:3, 3]
                    if (pc[:, 2] < 0.05).any(): continue
                    uv = np.stack([pc[:, 0] / pc[:, 2] * K[0, 0] + K[0, 2], pc[:, 1] / pc[:, 2] * K[1, 1] + K[1, 2]], 1)
                    cv2.fillConvexPoly(m, cv2.convexHull(np.clip(uv, -1e4, 1e4).astype(np.int32)), 1)
            m = m.astype(bool); tried[side] += 1
            if m.sum() > 0 and (m & PM[f]).sum() >= 0.3 * m.sum(): keep[side].add(f)
        for o in objs:
            o["boxes"] = [b for b in o["boxes"] if int(b["frame"]) in keep[side]]
    out = [o for o in WEAR if o["boxes"]]
    est = []
    try:
        det, _ = p1_hands.detect(sid); sm = p1_hands.smooth(det, N)
        for side in "LR":
            sm[side] = {f: v for f, v in sm[side].items() if f not in keep[side]}
        est = p1_hands.objects(sm)
        for o in est:
            o["id"] = o["id"].replace("wearer_hand_", "wearer_hand_est_"); o["wearer"] = True
            o["provenance"]["note"] = "Nymeria: XSens arm failed the photo gate on these frames -> photo-estimated hand"
    except Exception as e:
        est = []; print("p1_hands failed", e)
    rep = dict(arm_frames_xsens_tried=tried, arm_frames_xsens_kept={k: len(v) for k, v in keep.items()},
               est_hand_frames={o["id"]: len(o["boxes"]) for o in est})
    return out + est, rep


def _head_med(h, ref_t, ref_p, ft):
    d = []
    for b in h["boxes"]:
        J = h["poses"].get(str(b["frame"]), h["poses"].get(b["frame"]))
        if not J: continue
        t = ft[int(b["frame"])]
        if not (ref_t[0] < t < ref_t[-1]): continue
        p = np.array([np.interp(t, ref_t, ref_p[:, k]) for k in range(3)]); d.append(np.linalg.norm(np.array(J[15]) - p))
    return (float(np.median(d)), len(d)) if d else (9.9, 0)


def merge_start(sid, H, Hs):
    """DEV10 / test: keep the package PHMR v1 tracks (better recall of non-GT people: Loc30 0.48 vs 0.31 with the start v2 tracks) and add
    the start chain's GT tracks: pt2 XSens (v1 duplicates of her, head median < 0.7 m, are dropped); the observer is found among the v1
    tracks by the GT head distance (build); if none matches, the start chain's observer track is added."""
    av = avail(sid); seq = av.get("seq"); ft, _ = frame_times(sid); rep = dict(added=[], dropped_dup=[])
    for g in [h for h in Hs if str(h.get("is_gt")) == "True"]:
        J = {int(f): np.array(v, float)[15] for f, v in (g.get("poses") or {}).items()}
        if not J: continue
        fr = sorted(J); rt = ft[fr]; rp = np.array([J[f] for f in fr])
        keep = []
        for h in H:
            m, n = _head_med(h, rt, rp, ft)
            if n >= 3 and m < 0.7: rep["dropped_dup"].append(h["id"])
            else: keep.append(h)
        H = keep + [g]; rep["added"].append(g["id"])
    if av.get("observer"):
        hb, _ = find_observer(sid, H, ft, cams(sid))
        if hb is None:
            for ob in [h for h in Hs if str(h.get("is_observer")) == "True"]:
                H = H + [ob]; rep["added"].append(ob["id"] + " (observer)")
    return H, rep


def _obs_2d(h, o, ft, cm, dt=0.0):
    """fraction of frames where the track head joint and the GT observer head project within 0.15 W of each other (both in front, GT in image)"""
    W = cm["width"]; H_ = cm["height"]; hit = n = 0
    for b in h["boxes"]:
        f = int(b["frame"]); J = h["poses"].get(str(f), h["poses"].get(f))
        if not J: continue
        K = np.array(cm["frames"][f]["K"]); w2c = np.linalg.inv(np.array(cm["frames"][f]["c2w"]))
        p = np.array([np.interp(ft[f] + dt, o["t"], o["p"][:, k]) for k in range(3)])
        a = w2c[:3, :3] @ np.array(J[15]) + w2c[:3, 3]; g = w2c[:3, :3] @ p + w2c[:3, 3]
        if a[2] < 0.1 or g[2] < 0.1: continue
        ua = a[:2] / a[2] * K[0, 0] + K[:2, 2]; ug = g[:2] / g[2] * K[0, 0] + K[:2, 2]
        if not (0 <= ug[0] < W and 0 <= ug[1] < H_): continue
        n += 1; hit += np.linalg.norm(ua - ug) < 0.15 * W
    return (hit / n if n else 0.0), n


def find_observer(sid, H, ft, cm):
    """observer track among unflagged tracks: best 2D head agreement (>= 40 % of >= 3 frames; PHMR depth along the ray can be 1-2 m off,
    Loc38 3-D median 1.08 m but 146/149 frames on the GT head in the image), else 3-D head median < 0.7 m"""
    av = avail(sid); o = np.load(f"{WK}/raw/{av['seq']}/observer_head.npz")
    ts = f"{WK}/raw/{av['seq']}/tsync.json"; dt = float(jload(ts).get("obs_dt", 0.0)) if os.path.exists(ts) else 0.0
    c2 = [(h,) + _obs_2d(h, o, ft, cm, dt) for h in H if str(h.get("is_gt")) != "True"]
    c2 = [c for c in c2 if c[2] >= 3 and c[1] >= 0.4 and c[2] >= 0.25 * len(c[0]["boxes"])]   # GT head in view on >= 25 % of the track (Loc36: 19 / 189 -> no)
    if c2:
        h, fr, n = max(c2, key=lambda c: (c[1], c[2])); return h, dict(rule="2D head", hit_frac=round(fr, 3), n=n)
    c3 = [(h,) + _head_med(h, o["t"], o["p"], ft) for h in H if str(h.get("is_gt")) != "True"]
    c3 = [c for c in c3 if c[2] >= 3 and c[1] < 0.7]
    if c3:
        h, m, n = min(c3, key=lambda c: c[1]); return h, dict(rule="3D head", head_med_m=round(m, 3), n=n)
    return None, None


def obs_sync(sid):
    """image check of the observer GT head (nymeria tsync.py scoring): per dt in [-2, 2] s, frames where the projected GT head lies inside a
    SAM person mask / frames where it is in the image.  -> (score at the chosen dt, chosen dt, n).  dt = best only when it beats dt=0 by
    >= max(3 frames, 10 %), else 0.  Cached in _nymgt/<seq>/obs_sync_<sid>.json."""
    av = avail(sid); seq = av["seq"]; cf = f"{NG}/{seq}/obs_sync_{sid}.json"
    if os.path.exists(cf): return jload(cf)
    S = f"{WK}/segs/{sid}"; cm = jload(f"{S}/cameras.json"); W, H_ = cm["width"], cm["height"]
    stj = jload(f"{S}/obj_work/sam_tracks.json"); stz = np.load(f"{S}/obj_work/sam_tracks.npz")["m"]
    ppi = [i for i, p in enumerate(stj["prompts"]) if p["text"] == "person"]; pm = {}
    for j, (pi, oid, f, pb) in enumerate(stj["items"]):
        if pi in ppi:
            m = np.unpackbits(stz[j])[:H_ * W].reshape(H_, W).astype(bool)
            if m.sum() >= 30: pm[f] = pm[f] | m if f in pm else m
    o = np.load(f"{WK}/raw/{seq}/observer_head.npz"); T, X = o["t"], o["p"]
    Ks = [np.array(f["K"]) for f in cm["frames"]]; Cs = [np.array(f["c2w"]) for f in cm["frames"]]; ts = np.array([f["t_device_s"] for f in cm["frames"]])
    def score(dt):
        n = m_ = 0
        for f in range(len(ts)):
            t = ts[f] + dt
            if not (T[0] < t < T[-1]): continue
            i = np.searchsorted(T, t); Xc = (X[i] - Cs[f][:3, 3]) @ Cs[f][:3, :3]
            if Xc[2] < 0.3: continue
            u = int(Ks[f][0, 0] * Xc[0] / Xc[2] + Ks[f][0, 2]); v = int(Ks[f][1, 1] * Xc[1] / Xc[2] + Ks[f][1, 2])
            if not (0 <= u < W and 0 <= v < H_) or f not in pm: continue
            m_ += 1; n += bool(pm[f][max(0, v - 4):v + 5, max(0, u - 4):u + 5].any())
        return n, m_
    res = {round(float(d), 2): score(d) for d in np.arange(-2.0, 2.001, 0.1)}
    b = max(res, key=lambda d: res[d][0]); z = res[0.0]
    dt = b if res[b][0] - z[0] >= max(3, 0.1 * max(1, z[1])) else 0.0
    out = dict(dt=dt, hits=res[dt][0], n=res[dt][1], score=round(res[dt][0] / max(1, res[dt][1]), 3), at0=list(z), best=[b] + list(res[b]))
    jdump(out, cf); return out
