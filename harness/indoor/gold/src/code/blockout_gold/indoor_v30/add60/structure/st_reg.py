

import sys, os, json, numpy as np, open3d as o3d
P = (__import__('os').environ['V2B_PROJ']); WK = f"{P}/data/indoor_v30/nymeria_work"
C = os.path.dirname(os.path.abspath(__file__))
L = sys.argv[1]; info = json.load(open(f"{C}/locs.json")); main = info["main"][L]; others = [s for s in info["locs"][L] if s != main]
OD = f"{WK}/struct/{L}"; os.makedirs(OD, exist_ok=True)
R = f"{WK}/struct/recs"

def load(seq, rec="recording_head"):
    f = f"{R}/{seq}__{rec}.npz"
    return np.load(f) if os.path.exists(f) else None

m0 = load(main); Pm = [m0["P"]]; Dm = [m0["d"]]; Tm = [m0["traj"]]; tags = ["head"]
mo = load(main, "recording_observer")
if mo is not None:
    Pm.append(mo["P"]); Dm.append(mo["d"]); Tm.append(mo["traj"]); tags.append("observer")
PT = np.vstack(Pm)
RES = 0.1

def dens(X, lo, n):
    H, _, _ = np.histogram2d(X[:, 0], X[:, 1], bins=[n, n], range=[[lo[0], lo[0] + n * RES], [lo[1], lo[1] + n * RES]])
    H = np.log1p(H); H -= H.mean(); return H

def pcd(X, vox):
    p = o3d.geometry.PointCloud(); p.points = o3d.utility.Vector3dVector(X.astype(np.float64))
    p = p.voxel_down_sample(vox); p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 3, max_nn=30)); return p

ctr = np.median(PT[:, :2], 0); N = 512; lo = ctr - N * RES / 2
Ht = dens(PT, lo, N); Ft = np.fft.rfft2(Ht)
zt, _ = np.histogram(PT[:, 2], bins=400, range=(-10, 10))
tgt_f = pcd(PT, 0.05); tgt_c = pcd(PT, 0.15)
res = dict(loc=L, main=main, main_tags=tags, recs=[])
acc_P = [PT]; acc_D = [np.concatenate(Dm)]; acc_T = [(t, x) for t, x in zip(tags, Tm)]
for s in others:
    z = load(s)
    if z is None:
        res["recs"].append(dict(seq=s, ok=False, why="no points")); continue
    S = z["P"]; cs = np.median(S[:, :2], 0)
    src_c = pcd(S, 0.15); src_f = pcd(S, 0.05)

    ri = o3d.pipelines.registration.registration_icp(src_f, tgt_f, 0.05, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                                     o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
    Ti = np.asarray(ri.transformation); tilt = float(np.degrees(np.arccos(np.clip(Ti[2, 2], -1, 1))))
    if ri.fitness >= 0.35 and ri.inlier_rmse <= 0.035 and tilt <= 1.0 and np.linalg.norm(Ti[:3, 3]) < 0.1:
        res["recs"].append(dict(seq=s, ok=True, init="identity", fitness=round(ri.fitness, 3), rmse=round(ri.inlier_rmse, 4), tilt_deg=round(tilt, 3), T=Ti.tolist()))
        print(s, "identity fit", round(ri.fitness, 3), "rmse", round(ri.inlier_rmse, 4), "OK", flush=True)
        acc_P.append((S @ Ti[:3, :3].T + Ti[:3, 3]).astype(np.float32)); acc_D.append(z["d"]); tr = z["traj"].astype(np.float64); acc_T.append((s, tr @ Ti[:3, :3].T + Ti[:3, 3]))
        continue
    best = (-1e9, 0, 0, 0)
    for yd in range(0, 360, 1):
        a = np.deg2rad(yd); Rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        Q = (S[:, :2] - cs) @ Rz.T + ctr
        Hs = dens(Q, lo, N)
        cc = np.fft.irfft2(Ft * np.conj(np.fft.rfft2(Hs)), s=(N, N))
        k = np.argmax(cc); v = cc.flat[k]
        if v > best[0]:
            i, j = np.unravel_index(k, cc.shape); i = i if i < N / 2 else i - N; j = j if j < N / 2 else j - N
            best = (v, yd, i * RES, j * RES)
    v, yd, dx, dy = best
    a = np.deg2rad(yd); Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t2 = ctr + np.array([dx, dy]) - Rz[:2, :2] @ cs
    zs, _ = np.histogram(S[:, 2], bins=400, range=(-10, 10))
    cz = np.correlate(np.log1p(zt) - np.log1p(zt).mean(), np.log1p(zs) - np.log1p(zs).mean(), "full"); dz = (np.argmax(cz) - 399) * 0.05
    T0 = np.eye(4); T0[:3, :3] = Rz; T0[:2, 3] = t2; T0[2, 3] = dz
    r1 = o3d.pipelines.registration.registration_icp(src_c, tgt_c, 0.5, T0, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                                     o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
    r2 = o3d.pipelines.registration.registration_icp(src_f, tgt_f, 0.15, r1.transformation, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                                     o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
    r3 = o3d.pipelines.registration.registration_icp(src_f, tgt_f, 0.05, r2.transformation, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                                     o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
    T = np.asarray(r3.transformation); tilt = float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))
    ok = r3.fitness >= 0.35 and r3.inlier_rmse <= 0.035 and tilt <= 1.0
    res["recs"].append(dict(seq=s, ok=bool(ok), fft_yaw=yd, fit_coarse=round(r1.fitness, 3), fitness=round(r3.fitness, 3), rmse=round(r3.inlier_rmse, 4),
                            tilt_deg=round(tilt, 3), T=T.tolist()))
    print(s, "yaw", yd, "fit", round(r3.fitness, 3), "rmse", round(r3.inlier_rmse, 4), "tilt", round(tilt, 2), "OK" if ok else "reject", flush=True)
    if ok:
        acc_P.append((S @ T[:3, :3].T + T[:3, 3]).astype(np.float32)); acc_D.append(z["d"])
        tr = z["traj"].astype(np.float64); acc_T.append((s, tr @ T[:3, :3].T + T[:3, 3]))
json.dump(res, open(f"{OD}/reg.json", "w"), indent=1)
np.savez_compressed(f"{OD}/merged.npz", P=np.vstack(acc_P).astype(np.float32), SRC=np.concatenate([np.full(len(x), i, np.int16) for i, x in enumerate(acc_P)]), D=np.concatenate(acc_D).astype(np.float32), n_main=len(PT),
                    traj=np.vstack([x for _, x in acc_T]).astype(np.float32),
                    traj_src=np.concatenate([np.full(len(x), i) for i, (_, x) in enumerate(acc_T)]), traj_names=np.array([t for t, _ in acc_T]))
print("accepted", sum(r["ok"] for r in res["recs"]), "/", len(others))
