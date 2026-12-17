"""L2 prep (local_p1): whole-room shell input for st_fit.py (copied from indoor_v30/structure, the MPS shell fitter).
Writes _st/segs/<sid>/{seg.json, cameras.json} and _st/struct/<loc>/merged.npz {P, D, SRC, traj, traj_src}:
  Nymeria: loc = the Nymeria location, merged.npz = MPS semidense GT points of ALL recordings at that location (nymeria_work, multi-segment merge).
  ADT / EgoBody / LaMAR: loc = sid, P = the metric GT mesh (twin / scan / laser) sampled area-weighted, 3 cm voxel; traj = this segment's GT camera path.
usage: python p1_l2prep.py SID"""
import sys, os, numpy as np
from tcommon import *
sid = sys.argv[1]; ST = f"{OUT}/_st"; os.makedirs(f"{ST}/segs/{sid}", exist_ok=True)
cm = cams(sid); jdump(cm, f"{ST}/segs/{sid}/cameras.json")
if sid.startswith("nym_"):
    loc = jload(f"{P}/data/indoor_v30/nymeria_work/segs/{sid}/seg.json")["location"]
    os.makedirs(f"{ST}/struct/{loc}", exist_ok=True); dst = f"{ST}/struct/{loc}/merged.npz"
    if not os.path.lexists(dst):
        os.symlink(f"{P}/data/indoor_v30/nymeria_work/struct/{loc}/merged.npz", dst)
else:
    loc = sid; os.makedirs(f"{ST}/struct/{loc}", exist_ok=True)
    V, F = load_mesh(sid, aug=False); n, a = tri_normals(V, F); rng = np.random.default_rng(0)
    cnt = rng.poisson(np.clip(a * 2500, 0, 2000)); idx = np.repeat(np.arange(len(F)), cnt)
    r1 = np.sqrt(rng.random(len(idx))); r2 = rng.random(len(idx))
    X = (1 - r1)[:, None] * V[F[idx, 0]] + (r1 * (1 - r2))[:, None] * V[F[idx, 1]] + (r1 * r2)[:, None] * V[F[idx, 2]]
    X = np.concatenate([X, V])
    k = np.floor(X / 0.03).astype(np.int64); _, u = np.unique(k, axis=0, return_index=True); X = X[u].astype(np.float32)
    C = np.array([np.array(f["c2w"])[:3, 3] for f in cm["frames"]], np.float32)
    np.savez_compressed(f"{ST}/struct/{loc}/merged.npz", P=X, D=np.zeros(len(X), np.float32), SRC=np.zeros(len(X), np.int16), traj=C, traj_src=np.zeros(len(C), np.int16))
    print(sid, "mesh points", len(X))
jdump(dict(sid=sid, location=loc, ds=ds_of(sid)), f"{ST}/segs/{sid}/seg.json")
print(sid, "L2 prep loc", loc)
