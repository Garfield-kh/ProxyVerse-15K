

import sys, json, time, numpy as np, cv2
sys.path.insert(0, __import__("os").path.dirname(__file__))
from nymlib import *
seq = sys.argv[1]; t0 = time.time()
tt, TT = load_traj(seq); ct, cp, cT = load_calib(seq); Pw = load_points(seq)
cap = cv2.VideoCapture(video_path(seq)); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
base = ct[0]
print(seq, "frames", N, "fps", fps, "traj", tt[0], tt[-1], "calib", ct[0], ct[-1], "pts", len(Pw), round(time.time() - t0, 1), flush=True)
idx = np.linspace(N * 0.05, N * 0.95, 30).astype(int)
G = {}
for i in idx:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, im = cap.read()
    if not ok:
        continue
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    G[int(i)] = cv2.GaussianBlur(gm, (0, 0), 2.0)
rng = np.random.default_rng(0)
SUB = {}
for i in G:
    c = pose_at(tt, TT, base + i / fps)[0][:3, 3]
    d = np.linalg.norm(Pw - c, axis=1); sel = np.nonzero((d < 6) & (d > 0.2))[0]
    if len(sel) > 20000:
        sel = rng.choice(sel, 20000, replace=False)
    SUB[i] = Pw[sel]

def score(off, rot, dt=1.0 / fps, frames=None):
    s = []
    for i in (frames or G):
        t = base + off + i * dt
        Twd = pose_at(tt, TT, t)[0]; p, Tdc = calib_at(ct, cp, cT, t); pp = scaled_params(p)
        Tcw = np.linalg.inv(Twd @ Tdc)
        if len(SUB[i]) < 500:
            continue
        X = SUB[i] @ Tcw[:3, :3].T + Tcw[:3, 3]; X = X[X[:, 2] > 0.2]
        uv = raw2prev(fisheye_project(pp, X), rot)
        r = np.hypot(uv[:, 0] - 704, uv[:, 1] - 704); m = (r < 650)
        u = uv[m].astype(int)
        if len(u) < 200:
            continue
        s.append(G[i][u[:, 1], u[:, 0]].mean() / (G[i].mean() + 1e-6))
    return float(np.mean(s)) if s else 0.0

res = {}
for rot in ("cw", "ccw", "none"):
    offs = np.arange(-4.0, 4.0001, 1.0 / 15)
    sc = [score(o, rot) for o in offs]; k = int(np.argmax(sc))
    res[rot] = (float(offs[k]), sc[k], float(np.median(sc)))
    print(rot, "best off", round(offs[k], 3), "score", round(sc[k], 3), "median", round(np.median(sc), 3), round(time.time() - t0, 1), flush=True)

def upz(rot_):
    M_ = np.eye(4); M_[:3, :3] = R_up2raw(rot_); v = []
    for i in G:
        t = base + res[rot_][0] + i / fps; v.append(-(pose_at(tt, TT, t)[0] @ calib_at(ct, cp, cT, t)[1] @ M_)[2, 1])
    return float(np.median(v))
upzs = {r: upz(r) for r in res}; print("up.z", upzs, flush=True)
rot = max([r for r in res if upzs[r] > .3] or list(res), key=lambda r: res[r][1])
o0 = res[rot][0]
fine = np.arange(o0 - 0.1, o0 + 0.1001, 1.0 / 120); sc = [score(o, rot) for o in fine]; off = float(fine[int(np.argmax(sc))])

ks = sorted(G); half = len(ks) // 2
oe = max(fine, key=lambda o: score(o, rot, frames=ks[:half])); ol = max(fine, key=lambda o: score(o, rot, frames=ks[half:]))
out = dict(seq=seq, base=base, off=off, dt=1.0 / fps, rot=rot, n_frames=N, fps=fps, coarse=res, upz=upzs, score0=score(0.0, rot), score=max(sc),
           off_early=float(oe), off_late=float(ol), note="t(i) = base + off + i*dt (device tracking s); preview = raw rotated by rot")
json.dump(out, open(__import__("os").environ.get("ALIGN_OUT") or f"{WK}/raw/{seq}/align.json", "w"), indent=1)
print(json.dumps(out), round(time.time() - t0, 1), "s", flush=True)
