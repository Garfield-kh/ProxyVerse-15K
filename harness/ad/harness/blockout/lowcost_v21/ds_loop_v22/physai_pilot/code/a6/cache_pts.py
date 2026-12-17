#!/usr/bin/env python3
"""A6: per-key LiDAR cache (same data + labelling as road45 r45_common.load_points: motion-compensated world LiDAR,
front-camera seg label by projection, 255 = not in the front camera).  every 3rd sweep, random 30 % of points (seed 0).
out: a6/pts/<key>.npz  X float32, I u8, L u8, F int16."""
import sys, os, json, glob
import numpy as np, cv2
cv2.setNumThreads(1)
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/road45'))
import r45_common as RC
PP = RC.PP
key = sys.argv[1]; step = 3; keep = 0.30; rmax = 100.0
out = f"{PP}/a6/pts/{key}.npz"
seq = RC.seq_of(key); Kc, C = RC.cams(seq)
fl = sorted(glob.glob(f"{PP}/raw/{key}/lidar/*.npz"))
meta = json.load(open(f"{PP}/labels/_seqrun/physai/{seq}/meta.json")); IW, IH = float(meta["W"]), float(meta["H"])
rng = np.random.default_rng(0)
X, I, L, F = [], [], [], []
for fi, f in enumerate(fl):
    if fi % step: continue
    z = np.load(f); xyz = z["xyz"].astype(np.float64); it = z["inten"]
    sel = rng.random(len(xyz)) < keep; xyz, it = xyz[sel], it[sel]
    c = C[fi]; r = np.linalg.norm(xyz[:, :2] - c[:2, 3], axis=1); m = r < rmax; xyz, it = xyz[m], it[m]
    lab = np.full(len(xyz), 255, np.uint8)
    sp = f"{PP}/labels/_seqrun/physai/{seq}/seg/{fi:05d}.png"
    if os.path.exists(sp):
        seg = cv2.imread(sp, cv2.IMREAD_UNCHANGED); h, w = seg.shape[:2]
        w2c = np.linalg.inv(c); pc = np.einsum("ij,nj->ni", w2c[:3, :3], xyz) + w2c[:3, 3]; ok = pc[:, 2] > 0.5
        zz = np.maximum(pc[:, 2], 1e-3)
        u = (Kc[fi][0, 0] * pc[:, 0] / zz + Kc[fi][0, 2]) * (w / IW)
        v = (Kc[fi][1, 1] * pc[:, 1] / zz + Kc[fi][1, 2]) * (h / IH)
        ok &= (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        lab[ok] = seg[v[ok].astype(int), u[ok].astype(int)]
    X.append(xyz.astype(np.float32)); I.append(it); L.append(lab); F.append(np.full(len(xyz), fi, np.int16))
os.makedirs(os.path.dirname(out), exist_ok=True)
np.savez(out, X=np.concatenate(X), I=np.concatenate(I), L=np.concatenate(L), F=np.concatenate(F))
print(key, sum(len(x) for x in X), "pts; labelled", float(np.mean(np.concatenate(L) != 255)))
