

import sys, os, glob, subprocess, io, json
import numpy as np, pandas as pd
P = (__import__('os').environ['V2B_PROJ'])
RAW = f"{P}/data/nymeria/raw"; WK = f"{P}/data/indoor_v30/nymeria_work"
seq = sys.argv[1]; rec = sys.argv[2] if len(sys.argv) > 2 else "recording_head"
out = f"{WK}/struct/recs/{seq}__{rec}.npz"
os.makedirs(os.path.dirname(out), exist_ok=True)
if os.path.exists(out):
    print("exists", out); sys.exit(0)

def stream(member):
    loc = f"{WK}/raw/{seq}/{rec}/mps/slam/{os.path.basename(member)}"
    if os.path.exists(loc):
        return open(loc, "rb")
    z = glob.glob(f"{RAW}/{seq}/*_{rec}.zip") or glob.glob(f"{WK}/dl/{seq}/*_{rec}.zip")
    if not z:
        raise SystemExit(f"no zip for {seq} {rec}")
    p = subprocess.Popen(["unzip", "-p", z[0], f"{rec}/mps/slam/{member}"], stdout=subprocess.PIPE)
    return p.stdout

df = pd.read_csv(stream("semidense_points.csv.gz"), compression="gzip", usecols=["px_world", "py_world", "pz_world", "inv_dist_std", "dist_std"])
a = df.to_numpy(np.float32); del df
m = (a[:, 3] < 0.001) & (a[:, 4] < 0.15)
Pw = a[m, :3]; Ds = a[m, 4]

v = np.floor(Pw / 0.03).astype(np.int64)
u, inv, cnt = np.unique(v, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
S = np.zeros((len(u), 3)); np.add.at(S, inv, Pw); S /= cnt[:, None]
D = np.zeros(len(u)); np.add.at(D, inv, Ds); D /= cnt
tc = f"{WK}/raw/{seq}/{rec}/mps/slam/traj_100hz.npz"
if os.path.exists(tc):
    z = np.load(tc); t, T = z["t"], z["T"]; pos = T[:, :3, 3]
else:
    df = pd.read_csv(stream("closed_loop_trajectory.csv"), usecols=["tracking_timestamp_us", "tx_world_device", "ty_world_device", "tz_world_device"])
    a = df.to_numpy(np.float64); t = a[:, 0] * 1e-6; pos = a[:, 1:4]
k = np.r_[True, np.diff(np.floor(t * 2)) > 0]
np.savez_compressed(out, P=S.astype(np.float32), w=cnt.astype(np.int32), d=D.astype(np.float32), traj=pos[k].astype(np.float32), t=t[k], n_raw=len(Pw))
print(seq, rec, "pts", len(Pw), "->", len(S), "traj", int(k.sum()))
