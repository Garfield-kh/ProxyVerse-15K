"""p1_holo.py SID [--extract] [--diag]  (rgbd env; GPU only for the final cube depth render)
W300 HOLO_DEPTH_FILL (EgoBody adapter): the EgoBody static scan mesh misses whole areas (foodlab lounge: shell chairs, round
tables, tripods, sofa; scan cut at ~2.6 m; glass). The HoloLens2 'Depth Long Throw' stream of the same recording (raw/egocentric_depth.zip) sees
them. This module turns it into a second static depth source in the scene-mesh frame:
  1. files: Depth Long Throw.tar (PGM mm, 320x288) + _lut.bin (unit ray per pixel, camera frame) + _extrinsics.txt (rig->cam) + _rig2world.txt,
     PV pose file <rec>_pv.txt + PV file names (frame id -> PV timestamp). Extracted once into <base>/holo/.
  2. HoloLens world -> scene: no calibration pickle needed. For each of the 320 package frames the GT scene c2w (cameras.json, OpenCV axes) and the
     PV pose (pv2world, x right / y up / z back) are both known: T_i = c2w_i @ diag(1,-1,-1,1) @ inv(pv2world_i); T = robust mean (rotation via
     SVD of the summed rotations, translation median). Spread over frames is logged (rot deg / trans cm).
  3. depth frame points: X_cam = lut * d/1000 (0.3 < d < 6 m, active-brightness >= AB_MIN, no flying pixel 3x3 ratio <= 1.08),
     X_scene = T @ rig2world(t) @ inv(rig2cam) @ X_cam; only depth frames inside the package time window (+-0.3 s).
  4. people: points within 0.30 m of the GT SMPL-X joints (interactee + camera wearer, linearly interpolated to the depth time) are dropped.
  5. 3 cm voxels seen in >= 3 depth frames and in >= 25 % of the depth frames whose ray passes through them closer than their depth
     (static vote: free-space carving against moving / noisy points), > 6 cm from the scan mesh surface, above floor + 5 cm.
  6. large vertical planes (wall / glass partition / door seen by HoloLens but not in the scan) are found per building direction (structure
     dirs): 3 cm offset histogram of near-vertical voxels, peak with >= 1.2 m vertical span and >= 1.5 m2 -> those voxels get struct label 3
     (wall) so p1_l3m treats them as a wall band (no joining of furniture through a wall), and they are kept for the shell hole fill.
out: <base>/holofill.npz {V, F (12 tris per 3 cm cube), vox, nf, lab (0 object / 3 wall), T, CONF=2} and <base>/obj_work/holofill_depth.npz
(cube depth per frame). p1_l3m appends them (env P1_HOLO, default 1 when the file exists).
--diag: alignment numbers (median distance of HoloLens points to the scan mesh where the scan exists) + top-view png _diag/holo_SID.png."""
import sys, os, io, glob, json, tarfile, re, zipfile, numpy as np, cv2
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from tcommon import *

RAW = f"{P}/data/egobody/raw"
VS = 0.03
AB_MIN = int(os.environ.get("P1_HOLO_AB", "0"))   # 40 drops the black sofa / table tops (low IR return)
MINHIT = int(os.environ.get("P1_HOLO_MINHIT", "3"))
DMIN, DMAX = 0.3, float(os.environ.get("P1_HOLO_DMAX", "6.0"))
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def enabled(sid):
    """k7 W300 segment gate: base/holo_off.json (written when the A/B L6 result with the HoloLens fill is worse than without it, e.g.
    ego_seminar 0.067 vs 0.092) turns the fill off for that segment"""
    return (ds_of(sid) == "egobody" and os.environ.get("P1_HOLO", "1") == "1" and os.path.exists(f"{sd(sid)}/holofill.npz")
            and not os.path.exists(f"{sd(sid)}/holo_off.json"))


def augment(sid, V, F, lab=None):
    """scan mesh (+ struct labels) -> scan + HoloLens cubes appended at the end (indices of the scan triangles unchanged)"""
    if not enabled(sid): return (V, F, lab) if lab is not None else (V, F, None)
    z = np.load(f"{sd(sid)}/holofill.npz")
    if not len(z["F"]): return V, F, lab
    F2 = np.concatenate([F, z["F"].astype(np.int64) + len(V)]); V2 = np.concatenate([V, z["V"].astype(V.dtype)])
    lab2 = np.concatenate([lab, z["tlab"].astype(lab.dtype)]) if lab is not None else None
    return V2, F2, lab2


def aug_depth(sid, D):
    """per-frame scan depth -> nearest of scan / HoloLens cube depth"""
    p = f"{sd(sid)}/obj_work/holofill_depth.npz"
    if not enabled(sid) or not os.path.exists(p): return D
    Dh = np.load(p)["d"]
    if Dh.shape != D.shape: return D
    a = D.astype(np.float32); b = Dh.astype(np.float32); m = (b > 0) & ((a <= 0) | (b < a)); a[m] = b[m]
    return a.astype(D.dtype)


def rec_of(sid):
    s = open(f"{pkg(sid)}/materials/SOURCES.md").read(); return re.search(r"recording_[0-9A-Za-z_]+", s).group(0)


def extract(sid):
    hd = f"{sd(sid)}/holo"; os.makedirs(hd, exist_ok=True); rec = rec_of(sid)
    zd = zipfile.ZipFile(f"{RAW}/egocentric_depth.zip"); zc = zipfile.ZipFile(f"{RAW}/egocentric_color.zip")
    names = [n for n in zd.namelist() if f"/{rec}/" in n and "Depth Long Throw" in n]
    for n in names:
        dst = f"{hd}/{os.path.basename(n)}"
        if not os.path.exists(dst):
            with zd.open(n) as a, open(dst + ".tmp", "wb") as b:
                while True:
                    buf = a.read(1 << 24)
                    if not buf: break
                    b.write(buf)
            os.replace(dst + ".tmp", dst)
    cn = [n for n in zc.namelist() if f"/{rec}/" in n]
    pv = [n for n in cn if n.endswith("_pv.txt")][0]; open(f"{hd}/pv.txt", "wb").write(zc.read(pv))
    open(f"{hd}/pv_files.txt", "w").write("\n".join(os.path.basename(n) for n in cn if "/PV/" in n and n.endswith(".jpg")))
    print(sid, "extracted", rec, len(names), "depth files", flush=True)


def load_pv(hd):
    L = open(f"{hd}/pv.txt").read().strip().split("\n")[1:]; out = {}
    for l in L:
        a = l.split(","); out[int(a[0])] = np.array(list(map(float, a[3:19]))).reshape(4, 4)
    f2t = {}
    for n in open(f"{hd}/pv_files.txt").read().split():
        m = re.match(r"(\d+)_frame_(\d+)\.jpg", n)
        if m: f2t[int(m.group(2))] = int(m.group(1))
    return out, f2t


def fit_T(sid, hd):
    cm = cams(sid); h = np.load(f"{pkg(sid)}/materials/labels/humans_gt.npz"); fids = h["interactee_fids"]
    pv, f2t = load_pv(hd); Ts, ts = [], []
    for i, f in enumerate(fids):
        t = f2t.get(int(f))
        if t is None or t not in pv: ts.append(None); continue
        ts.append(t); c2w = np.array(cm["frames"][i]["c2w"]); Ts.append(c2w @ FLIP @ np.linalg.inv(pv[t]))
    Ts = np.array(Ts); U, _, Vt = np.linalg.svd(Ts[:, :3, :3].sum(0)); R = U @ Vt
    if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
    tr = np.median(Ts[:, :3, 3], 0); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tr
    ang = [np.degrees(np.arccos(np.clip((np.trace(R.T @ q[:3, :3]) - 1) / 2, -1, 1))) for q in Ts]
    dt = np.linalg.norm(Ts[:, :3, 3] - tr, axis=1)
    return T, np.array([t if t is not None else -1 for t in ts], np.int64), dict(n=len(Ts), rot_deg_p50=float(np.median(ang)), rot_deg_p95=float(np.percentile(ang, 95)),
                                                                                  trans_cm_p50=float(np.median(dt) * 100), trans_cm_p95=float(np.percentile(dt, 95) * 100))


def depth_frames(hd):
    lut = np.fromfile(f"{hd}/Depth Long Throw_lut.bin", np.float32).reshape(-1, 3)
    r2c = np.loadtxt(f"{hd}/Depth Long Throw_extrinsics.txt", delimiter=",").reshape(4, 4)
    rw = {}
    for l in open(f"{hd}/Depth Long Throw_rig2world.txt").read().strip().split("\n"):
        a = l.split(","); rw[int(a[0])] = np.array(list(map(float, a[1:17]))).reshape(4, 4)
    return lut, r2c, rw


def iter_depth(hd, keep_ts):
    """yields (ts, depth uint16 HxW, ab uint16 HxW) for the depth timestamps in keep_ts"""
    tf = tarfile.open(f"{hd}/Depth Long Throw.tar"); mem = {m.name: m for m in tf.getmembers()}
    for t in sorted(keep_ts):
        n, na = f"{t}.pgm", f"{t}_ab.pgm"
        if n not in mem: continue
        d = cv2.imdecode(np.frombuffer(tf.extractfile(mem[n]).read(), np.uint8), cv2.IMREAD_UNCHANGED)
        ab = cv2.imdecode(np.frombuffer(tf.extractfile(mem[na]).read(), np.uint8), cv2.IMREAD_UNCHANGED) if na in mem else None
        yield t, d, ab


def frame_points(d, ab, lut):
    H, W = d.shape; df = d.astype(np.float32) / 1000.0; v = (df > DMIN) & (df < DMAX)
    if ab is not None: v &= ab >= AB_MIN
    mx = ndi.maximum_filter(np.where(v, df, 0), 3); mn = ndi.minimum_filter(np.where(v, df, 1e9), 3); v &= ~(mx / np.maximum(mn, 1e-6) > 1.08)
    idx = np.nonzero(v.ravel())[0]
    return lut[idx] * df.ravel()[idx, None], idx



def tri_sample_tree(V, F):
    """scan surface proxy: vertices + triangle centroids + edge midpoints (scan triangles are 2-5 cm) with the triangle normal"""
    A, B, C_ = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; n = np.cross(B - A, C_ - A); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    X = np.concatenate([(A + B + C_) / 3, (A + B) / 2, (B + C_) / 2, (A + C_) / 2]); N_ = np.concatenate([n] * 4)
    return cKDTree(X), N_, X


def refine_t(T, frames, tree, N_, Xs):
    """translation-only point-to-plane refinement of T on HoloLens points within 8 cm of the scan (timing / calibration residual)"""
    for it in range(4):
        P_, Q_, Nn = [], [], []
        for t, Xc, M in frames:
            X = Xc[::7] @ (T @ M)[:3, :3].T + (T @ M)[:3, 3]; d, j = tree.query(X, distance_upper_bound=0.08); f = np.isfinite(d)
            P_.append(X[f]); Q_.append(Xs[j[f]]); Nn.append(N_[j[f]])
        P_, Q_, Nn = np.concatenate(P_), np.concatenate(Q_), np.concatenate(Nn); r = ((Q_ - P_) * Nn).sum(1)
        w = 1.0 / np.maximum(np.abs(r), 0.01); Aq = (Nn * w[:, None]).T @ Nn; bq = (Nn * (w * r)[:, None]).sum(0)
        dt = np.linalg.solve(Aq + 1e-6 * np.eye(3), bq); T = T.copy(); T[:3, 3] += dt
        if np.linalg.norm(dt) < 0.002: break
    return T, float(np.median(np.abs(r)))


def people_mask(X, t, pvts, J):
    """True for points within 0.30 m of any GT SMPL-X joint (interactee + camera wearer) at depth time t (linear interpolation over the package
    frames' PV timestamps)"""
    ok = pvts > 0; tt = pvts[ok]; m = np.zeros(len(X), bool)
    k = np.searchsorted(tt, t); k0, k1 = max(0, k - 1), min(len(tt) - 1, k)
    a = 0.0 if k1 == k0 else np.clip((t - tt[k0]) / max(1, tt[k1] - tt[k0]), 0, 1)
    for Jx in J:
        Jo = Jx[ok]; Jt = (1 - a) * Jo[k0] + a * Jo[k1]
        if not np.isfinite(Jt).all(): continue
        d, _ = cKDTree(Jt).query(X, distance_upper_bound=0.30); m |= np.isfinite(d)
    return m


def wall_planes(ctr, dirs, fz, min_span=(1.2, 2.0), min_area=1.5):
    """voxels on large vertical planes along the building directions: 3 cm offset histogram per direction; a peak whose voxels span from below
    floor + 0.5 m to above floor + 2.0 m and cover >= 1.5 m2 -> those voxels (+-1 bin) are wall"""
    lab = np.zeros(len(ctr), np.int8)
    for th in list(dirs) + [d + np.pi / 2 for d in dirs]:
        n = np.array([np.cos(th), np.sin(th)]); s = ctr[:, :2] @ n; b = np.floor(s / VS).astype(np.int64); u, inv, cnt = np.unique(b, return_inverse=True, return_counts=True)
        for q in np.nonzero(cnt * VS * VS >= min_area)[0]:
            m = (inv == q)
            if m.sum() * VS * VS < min_area: continue
            z = ctr[m, 2] - fz
            if np.percentile(z, 3) > min_span[0] or np.percentile(z, 97) < min_span[1]: continue
            # in-plane continuity: the largest 2-D connected run (6 cm cells) must hold the area
            tvec = np.array([-n[1], n[0]]); uu = np.floor(ctr[m, :2] @ tvec / 0.06).astype(int); zz = np.floor(z / 0.06).astype(int)
            g = np.zeros((uu.max() - uu.min() + 1, zz.max() - zz.min() + 1), bool); g[uu - uu.min(), zz - zz.min()] = True
            lb, nl = ndi.label(ndi.binary_closing(g, np.ones((3, 3))) | g)
            if nl == 0: continue
            big = np.bincount(lb.ravel())[1:].max() * 0.06 * 0.06
            if big < min_area: continue
            near = np.abs(s - (u[q] + 0.5) * VS) <= 1.5 * VS; lab[near] = 3
    return lab


def fill(sid, gpu_render=True):
    hd = f"{sd(sid)}/holo"; t_0 = __import__("time").time()
    if not os.path.exists(f"{hd}/pv.txt"): extract(sid)
    T, pvts, info = fit_T(sid, hd); print(sid, "T fit", json.dumps(info), flush=True)
    lut, r2c, rw = depth_frames(hd); c2r = np.linalg.inv(r2c)
    good = pvts[pvts > 0]; t0, t1 = good.min() - 3_000_000, good.max() + 3_000_000
    dts = [t for t in rw if t0 <= t <= t1]
    st = jload(f"{sd(sid)}/structure.json"); fz = st["info"]["floor_z"]; dirs = [np.deg2rad(d) for d in st["info"].get("dirs_deg", [])]
    V, F = load_mesh(sid, aug=False); tree, N_, Xs = tri_sample_tree(V, F)
    frames = []
    for t, d, ab in iter_depth(hd, dts):
        Xc, idx = frame_points(d, ab, lut); frames.append((t, Xc, rw[t] @ c2r, d))
    T, res = refine_t(T, [(a, b, c) for a, b, c, _ in frames], tree, N_, Xs); info["icp_res_cm"] = round(res * 100, 2); info["T_refined_t"] = T[:3, 3].tolist()
    h = np.load(f"{pkg(sid)}/materials/labels/humans_gt.npz"); J = [h[k] for k in ("interactee_joints55", "camera_wearer_joints55") if k in h.files]
    # pass 1: hits per voxel
    hit = {}; npeople = 0
    for t, Xc, M, _ in frames:
        X = Xc @ (T @ M)[:3, :3].T + (T @ M)[:3, 3]; pm = people_mask(X, t, pvts, J); npeople += int(pm.sum()); X = X[~pm]
        X = X[X[:, 2] > fz + 0.05]
        for kk in np.unique(np.floor(X / VS).astype(np.int64), axis=0).view([("", np.int64)] * 3).ravel(): hit[kk.item()] = hit.get(kk.item(), 0) + 1
    keys = np.array([k for k, c in hit.items() if c >= MINHIT], np.int64).reshape(-1, 3); nh = np.array([hit[tuple(k)] for k in keys])
    ctr = (keys + 0.5) * VS; dd, _ = tree.query(ctr, distance_upper_bound=0.06); keep = ~np.isfinite(dd); ctr, nh, keys = ctr[keep], nh[keep], keys[keep]
    print(sid, "voxels hit>=3 off-scan", len(ctr), "people pts dropped", npeople, round(__import__("time").time() - t_0, 1), "s", flush=True)
    # pass 2: free-space votes (ray passes the voxel > 6 cm before its measured surface)
    lt = cKDTree(lut / np.linalg.norm(lut, axis=1, keepdims=True)); free = np.zeros(len(ctr), np.int32); seen = np.zeros(len(ctr), np.int32)
    for t, Xc, M, d in frames:
        W2 = np.linalg.inv(T @ M); pc = ctr @ W2[:3, :3].T + W2[:3, 3]; r = np.linalg.norm(pc, axis=1); ok = (r > DMIN) & (r < DMAX)
        if not ok.any(): continue
        ii = np.nonzero(ok)[0]; dist, pix = lt.query(pc[ii] / r[ii, None], distance_upper_bound=0.004); f = np.isfinite(dist); ii, pix = ii[f], pix[f]
        dm = d.ravel()[pix].astype(np.float32) / 1000.0; vld = (dm > DMIN) & (dm < DMAX + 1)
        seen[ii[vld & (np.abs(dm - r[ii]) < 0.06)]] += 1; free[ii[vld & (dm > r[ii] + 0.06)]] += 1
    stat = seen / np.maximum(seen + free, 1); keep = (stat >= 0.5) & (seen >= 2); ctr, nh = ctr[keep], nh[keep]
    # drop isolated specks: 26-connected components < 8 voxels
    kk = np.floor(ctr / VS).astype(np.int64); lo = kk.min(0); g = np.zeros(kk.max(0) - lo + 1, bool); g[tuple((kk - lo).T)] = True
    lb, _ = ndi.label(g, np.ones((3, 3, 3))); q = lb[tuple((kk - lo).T)]; sz = np.bincount(q); keep = sz[q] >= 8; ctr, nh = ctr[keep], nh[keep]
    lab = wall_planes(ctr, dirs, fz)
    print(sid, "static voxels", len(ctr), "wall voxels", int((lab == 3).sum()), round(__import__("time").time() - t_0, 1), "s", flush=True)
    cu = np.array([[a, b_, c] for a in (-1, 1) for b_ in (-1, 1) for c in (-1, 1)], float) * VS / 2
    fc = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    Vc = (ctr[:, None, :] + cu[None]).reshape(-1, 3); Fc = (fc[None] + 8 * np.arange(len(ctr))[:, None, None]).reshape(-1, 3); tl = np.repeat(lab, 12)
    info.update(n_depth=len(frames), n_vox=int(len(ctr)), n_wall=int((lab == 3).sum()))
    np.savez_compressed(f"{sd(sid)}/holofill.npz", V=Vc.astype(np.float32), F=Fc.astype(np.int64), vox=ctr.astype(np.float32), nf=nh, lab=lab, tlab=tl, T=T, CONF=2)
    jdump(info, f"{hd}/holofill_info.json")
    if gpu_render:
        sys.path.insert(0, f"{P}/code_sim/sim2blockout"); import rendering as RD
        cm = cams(sid); N = len(cm["frames"])
        GT = RD.GTRenderer([(Vc, Fc)]) if len(Fc) else None
        Df = np.stack([GT.frame(cm, f, 1.0, shade=False)[0] for f in range(N)]).astype(np.float16) if GT else np.zeros((N, 1, 1), np.float16)
        np.savez_compressed(f"{sd(sid)}/obj_work/holofill_depth.npz", d=Df)
    print(sid, "holofill done", json.dumps(info), round(__import__("time").time() - t_0, 1), "s", flush=True)
    return ctr, lab


def diag_png(sid):
    z = np.load(f"{sd(sid)}/holofill.npz"); ctr, lab = z["vox"], z["lab"]; V, F = load_mesh(sid, aug=False)
    allp = np.concatenate([V[::5, :2], ctr[:, :2]]); lo = allp.min(0) - 0.2; hi = allp.max(0) + 0.2; s = 50; W_, H_ = ((hi - lo) * s).astype(int) + 1
    im = np.full((H_, W_, 3), 255, np.uint8)
    def put(X, col):
        u = ((X[:, 0] - lo[0]) * s).astype(int); v = (im.shape[0] - 1 - (X[:, 1] - lo[1]) * s).astype(int); im[v, u] = col
    put(V[::3, :2], (180, 180, 180)); put(ctr[lab == 0, :2], (0, 0, 255)); put(ctr[lab == 3, :2], (255, 0, 0))
    cm = cams(sid)
    for fr in cm["frames"][::10]:
        c = np.array(fr["c2w"])[:2, 3]; cv2.circle(im, (int((c[0] - lo[0]) * s), int(im.shape[0] - 1 - (c[1] - lo[1]) * s)), 2, (0, 160, 0), -1)
    os.makedirs(f"{OUT}/_diag", exist_ok=True); cv2.imwrite(f"{OUT}/_diag/holo_{sid}.png", im)


if __name__ == "__main__":
    sid = sys.argv[1]
    if "--extract" in sys.argv: extract(sid)
    if "--png" not in sys.argv: fill(sid, gpu_render="--norender" not in sys.argv)
    diag_png(sid)
