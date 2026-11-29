#!/usr/bin/env python3
"""high-frequency smoothing of the RENDER camera positions only (rotation untouched: the pose rotation matches the video rotation).
Objects / ground are not moved (per-frame boxes are tracked in world and do not follow the camera spikes).
Position filter on the 15 fps camera track of a fixed scene json: per-axis running median (--med frames, default 5 = 0.33 s) then Gaussian
(--sig frames, default 0.75, truncate 2 -> +-2 frames); total support <= +-4 frames (~0.5 s).
Reports (at the render stride 2): camera shift cm; image displacement of the scene points (ground vertices, per-frame box corners, poly vertices)
between the original and smoothed camera, px (per-frame p95, then p50/p95/max over frames); translation-direction agreement with the video
(ORB + essential matrix; angle between pose and video inter-frame translation directions, frames with step > 8 cm).
usage: post/smoothcam.py --scene <fixed scene json> --ground <ground json> --key K --out <out json> --rep <json> [--med 5 --sig 0.75] [--no_vid]"""
import argparse, json, os, sys
sys.dont_write_bytecode = True
import numpy as np, cv2
from scipy.ndimage import median_filter, gaussian_filter1d
cv2.setNumThreads(1)
ap = argparse.ArgumentParser(); [ap.add_argument("--" + k, default="") for k in ("scene", "ground", "key", "out", "rep", "labels")]
ap.add_argument("--med", type=int, default=5); ap.add_argument("--sig", type=float, default=0.75); ap.add_argument("--no_vid", action="store_true"); a = ap.parse_args()
sc = json.load(open(a.scene)); C = np.array([f["c2w"] for f in sc["frames"]], float); P = C[:, :3, 3]
Ps = median_filter(P, size=(a.med, 1), mode="nearest") if a.med > 1 else P.copy()
if a.sig > 0: Ps = gaussian_filter1d(Ps, a.sig, axis=0, mode="nearest", truncate=2.0)
C2 = C.copy(); C2[:, :3, 3] = Ps
for f, M in zip(sc["frames"], C2): f["c2w"] = M.tolist()
sc["smoothcam_r66"] = dict(med=a.med, sig=a.sig, src=a.scene)
json.dump(sc, open(a.out, "w"))
# --- report at render stride 2
R = list(range(0, len(C), 2)); fr = [int(sc["frames"][i]["frame"]) for i in R]
sh = np.linalg.norm(Ps - P, axis=1)[R] * 100
g = json.load(open(a.ground)); G = np.array([p for o in g["objects"] for p in o["poly"]], float); G = np.unique(np.round(G, 2), axis=0)
stat = []; per = {}
for o in sc["objects"]:
    if "poly" in o and "height" in o:
        z0 = o.get("z0", 0.0); pts = [[x, y, z] for x, y, *_ in o["poly"] for z in (z0, z0 + o["height"])]; stat += pts
    for b in o.get("boxes", []):
        Rb = np.array(b["R"], float); s = np.array(b["size"], float) / 2; c = np.array(b["center"], float)
        cor = c + (np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * s) @ Rb.T
        if int(b["frame"]) == -1: stat += cor.tolist()
        else: per.setdefault(int(b["frame"]), []).extend(cor.tolist())
stat = np.array(stat).reshape(-1, 3); W, H = sc.get("width", 960), sc.get("height", 540)
def proj(M, K, X):
    Xc = (X - M[:3, 3]) @ M[:3, :3]; z = Xc[:, 2]; uv = Xc[:, :2] / np.maximum(z[:, None], 1e-6) * [K[0][0], K[1][1]] + [K[0][2], K[1][2]]; return uv, z
pf = []
for i, f in zip(R, fr):
    X = np.concatenate([G, stat] + ([np.array(per[f])] if f in per else []))
    K = sc["frames"][i]["K"]; u0, z0 = proj(C[i], K, X); u1, z1 = proj(C2[i], K, X)
    ok = (z0 > 1) & (z0 < 80) & (u0[:, 0] >= 0) & (u0[:, 0] < W) & (u0[:, 1] >= 0) & (u0[:, 1] < H)
    pf.append(float(np.percentile(np.linalg.norm(u1[ok] - u0[ok], axis=1), 95)) if ok.sum() > 10 else 0.0)
pf = np.array(pf)
rep = dict(key=a.key, med=a.med, sig=a.sig, cam_shift_cm_p50_p95_max=np.percentile(sh, [50, 95, 100]).round(2).tolist(),
           px_disp_perframe_p95__p50_p95_max=np.percentile(pf, [50, 95, 100]).round(2).tolist(), frames_px_gt3=int((pf > 3).sum()), frames_px_gt10=int((pf > 10).sum()), n_frames=len(pf),
           worst_frames=[dict(t=round(j / 7.5, 2), fr=int(j), px=round(float(pf[j]), 1), shift_cm=round(float(sh[j]), 1)) for j in np.argsort(-pf)[:8]])
def mets(Cx):
    Q = Cx[R, :3, 3]; step = np.linalg.norm(np.diff(Q, axis=0), axis=1) * 100; acc = np.linalg.norm(Q[2:] - 2 * Q[1:-1] + Q[:-2], axis=1) * 100
    return dict(step_p50_p95_max=np.percentile(step, [50, 95, 100]).round(1).tolist(), acc_p50_p95_max=np.percentile(acc, [50, 95, 100]).round(1).tolist())
rep["before"] = mets(C); rep["after"] = mets(C2)
if not a.no_vid:
    lj = json.load(open(os.path.join(a.labels, "%s.json" % a.key))); fd = lj["frames_dir"]; orb = cv2.ORB_create(3000); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    src = [int(sc["frames"][i].get("src_frame", sc["frames"][i]["frame"])) for i in R]
    def feat(f): return orb.detectAndCompute(cv2.imread(os.path.join(fd, "%05d.jpg" % f), cv2.IMREAD_GRAYSCALE), None)
    prev = feat(src[0]); ang0, ang1, tt = [], [], []
    for j in range(len(R) - 1):
        cur = feat(src[j + 1]); (k0, d0), (k1, d1) = prev, cur; prev = cur
        if d0 is None or d1 is None: continue
        m = bf.match(d0, d1)
        if len(m) < 30: continue
        p0 = np.float32([k0[x.queryIdx].pt for x in m]); p1 = np.float32([k1[x.trainIdx].pt for x in m]); K = np.array(sc["frames"][R[j]]["K"], float)
        E, inl = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3): continue
        n, Rv, tv, _ = cv2.recoverPose(E, p0, p1, K, mask=inl)
        if n < 50: continue
        cv_ = (-Rv.T @ tv).ravel(); cv_ /= np.linalg.norm(cv_)
        out = []
        for Cx in (C, C2):
            d = Cx[R[j], :3, :3].T @ (Cx[R[j + 1], :3, 3] - Cx[R[j], :3, 3]); out.append((np.linalg.norm(d), d / max(np.linalg.norm(d), 1e-9)))
        if out[0][0] < 0.08 or out[1][0] < 0.08: continue
        ang0.append(np.degrees(np.arccos(np.clip(out[0][1] @ cv_, -1, 1)))); ang1.append(np.degrees(np.arccos(np.clip(out[1][1] @ cv_, -1, 1)))); tt.append(round(j / 7.5, 2))
    ang0, ang1 = np.array(ang0), np.array(ang1)
    rep["video_tdir_angle_deg"] = dict(n=len(ang0), before_p50_p90=np.percentile(ang0, [50, 90]).round(1).tolist(), after_p50_p90=np.percentile(ang1, [50, 90]).round(1).tolist(),
                                       after_better_frac=round(float((ang1 < ang0).mean()), 3), mean_before=round(float(ang0.mean()), 1), mean_after=round(float(ang1.mean()), 1))
json.dump(rep, open(a.rep, "w"), indent=1); print(json.dumps(rep))
