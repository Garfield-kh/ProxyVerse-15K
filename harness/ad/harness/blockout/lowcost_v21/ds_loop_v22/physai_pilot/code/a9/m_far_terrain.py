

import argparse, json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD); sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/gm_360"))
import w2lib as W
D0, D1, CELL, SIG = 10.0, 20.0, 2.0, 10.0
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
S = json.load(open(a.inp)); L = W.Lidar(a.key); kg = cKDTree(L.Xg[:, :2])
T = [o for o in S["objects"] if o.get("category") in ("terrain", "ground") and len(o.get("poly") or []) >= 3]
V = np.concatenate([np.array(o["poly"], float) for o in T]) if T else np.zeros((0, 3))
log = dict(module="m_far_terrain", n_tiles=len(T))
if len(V):
    lo = V[:, :2].min(0) - CELL; n = ((V[:, :2].max(0) - lo) / CELL).astype(int) + 2
    ij = ((V[:, :2] - lo) / CELL).astype(int); Z = np.zeros(n); C = np.zeros(n)
    np.add.at(Z, (ij[:, 0], ij[:, 1]), V[:, 2]); np.add.at(C, (ij[:, 0], ij[:, 1]), 1.0)
    Zs = gaussian_filter(Z, SIG / CELL); Cs = gaussian_filter(C, SIG / CELL); F = Zs / np.maximum(Cs, 1e-6)
    dz = []; nchg = 0
    for o in T:
        P = np.array(o["poly"], float); d, _ = kg.query(P[:, :2]); w = np.clip((d - D0) / (D1 - D0), 0, 1)
        if not (w > 0).any(): continue
        q = ((P[:, :2] - lo) / CELL).astype(int); zs = F[q[:, 0], q[:, 1]]; znew = (1 - w) * P[:, 2] + w * zs
        dz.append(np.abs(znew - P[:, 2])); P[:, 2] = znew; o["poly"] = [[float(x), float(y), round(float(z), 4)] for x, y, z in P]; nchg += 1
    dz = np.concatenate(dz) if dz else np.zeros(1)
    log.update(n_changed=nchg, dz_p50=round(float(np.median(dz)), 2), dz_p90=round(float(np.percentile(dz, 90)), 2))
os.makedirs(a.out, exist_ok=True); json.dump(S, open(os.path.join(a.out, "scene.json"), "w")); json.dump(log, open(os.path.join(a.out, "m_far_terrain_log.json"), "w"), indent=1)
print("FAR_TERRAIN", json.dumps(log))
