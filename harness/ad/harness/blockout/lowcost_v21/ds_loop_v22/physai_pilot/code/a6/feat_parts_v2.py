

import sys, json, argparse, os
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/road45"))
import r45_common as RC

LAB = dict(road=0, sidewalk=1, building=2, wall=3, fence=4, pole=5, light=6, sign=7, veg=8, terrain=9, sky=10)
CATS = ("building", "wall")

def ground_grid(X, L, cell=2.0):

    g = np.floor(X[:, :2] / cell).astype(np.int64)
    u, inv = np.unique(g, axis=0, return_inverse=True); inv = inv.ravel()
    order = np.argsort(inv, kind="stable"); ks = inv[order]
    br = np.r_[0, np.flatnonzero(np.diff(ks)) + 1, len(ks)]
    gl = np.isin(L, (0, 1, 9))
    ctr, zz, ss = [], [], []
    for a, b in zip(br[:-1], br[1:]):
        idx = order[a:b]; z = X[idx, 2]; m = gl[idx]
        if m.sum() >= 5: zz.append(np.percentile(z[m], 5)); ss.append(1)
        elif len(z) >= 5: zz.append(np.percentile(z, 2)); ss.append(0)
        else: continue
        ctr.append((u[ks[a]] + 0.5) * cell)
    return cKDTree(np.array(ctr)), np.array(zz), np.array(ss)

def gz_at(G, xy, k=6):
    T, zz, ss = G
    d, i = T.query(np.atleast_2d(xy), k=k)
    z = zz[i]; s = ss[i]
    w = np.where(s > 0, 1.0, 0.3) / (d + 1.0)
    return (z * w).sum(1) / w.sum(1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("scene"); ap.add_argument("out")
    ap.add_argument("--step", type=int, default=3); a = ap.parse_args()
    S = json.load(open(a.scene))
    X, I, L, F = RC.load_points(a.key, frames_step=a.step, rmax=100.0)
    X = X.astype(np.float64)
    G = ground_grid(X, L)
    T2 = cKDTree(X[:, :2])
    seq = RC.seq_of(a.key); Kc, C = RC.cams(seq)
    ego = C[:, :3, 3]
    rows = []
    for oi, o in enumerate(S["objects"]):
        if o.get("category") not in CATS: continue
        for pi, p in enumerate(o.get("parts", [])):
            if p.get("shape") != "box": continue
            c = np.array(p["center"], float); sz = np.array(p["size"], float); R = np.array(p["R"], float)

            sg = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
            cw = c + (sg * sz) @ R.T
            zmin, zmax = cw[:, 2].min(), cw[:, 2].max()
            ax = np.argsort(sz)
            thin_dir = R[:, ax[0]]
            vert_thin = abs(thin_dir[2])

            fx = cw[:, :2]; hlen = float(np.max(np.linalg.norm(fx[:, None] - fx[None], axis=2)))
            g = float(gz_at(G, c[:2])[0])
            gfoot = gz_at(G, cw[:, :2]); gmin = float(gfoot.min())
            pad = np.array([0.3, 0.3, 0.3]); pad[ax[0]] = max(0.35, 0.35 - sz[ax[0]] / 2)
            rad = float(np.linalg.norm(sz[:2]) / 2 + 0.6 + np.linalg.norm(sz) * 0 )
            rad = float(0.5 * np.linalg.norm(cw[:, :2].max(0) - cw[:, :2].min(0)) + 0.6)
            idx = T2.query_ball_point(c[:2], rad)
            rec = dict(oid=o["id"], oi=oi, pi=pi, cat=o["category"], center=c.tolist(), size=sz.tolist(),
                       zmin=float(zmin), zmax=float(zmax), hlen=hlen, thin=float(sz[ax[0]]), mid=float(sz[ax[1]]), long=float(sz[ax[2]]),
                       vert_thin=float(vert_thin), gz=g, gz_min=gmin, bottom_ag=float(zmin - g), top_ag=float(zmax - g),
                       ego_d=float(np.min(np.linalg.norm(ego[:, :2] - c[:2], axis=1))))
            if idx:
                idx = np.array(idx)
                loc = (X[idx] - c) @ R
                m = np.all(np.abs(loc) <= sz / 2 + pad, axis=1)
                idx = idx[m]; loc = loc[m]
            n = int(len(idx)); rec["n"] = n
            if zmin - g > 1.0:
                jdx = np.array(T2.query_ball_point(c[:2], rad) or [0])
                lj = (X[jdx] - c) @ R
                hz = X[jdx, 2]
                inf = np.ones(len(jdx), bool)
                for k_ in range(3):
                    if abs(R[2, k_]) < 0.7: inf &= np.abs(lj[:, k_]) <= sz[k_] / 2 + 0.3
                rec["n_support"] = int((inf & (hz > g + 0.3) & (hz < zmin - 0.2)).sum())
            else:
                rec["n_support"] = None
            if n:
                lab = L[idx]; lv = lab[lab != 255]
                h = np.bincount(lv.astype(int), minlength=256)[:19] if len(lv) else np.zeros(19, int)
                rec["n_lab"] = int(len(lv)); rec["lab"] = h.tolist()
                zag = X[idx, 2] - g
                rec["pz"] = [float(np.percentile(zag, q)) for q in (5, 25, 50, 75, 95)]
                rec["pthick"] = float(np.percentile(loc[:, ax[0]], 90) - np.percentile(loc[:, ax[0]], 10))
                rec["inten"] = float(np.mean(I[idx])); rec["inten_p90"] = float(np.percentile(I[idx], 90))

                u = np.floor((loc[:, ax[2]] + sz[ax[2]] / 2) / 0.5); v = np.floor((loc[:, ax[1]] + sz[ax[1]] / 2) / 0.5)
                nu = max(1, int(np.ceil(sz[ax[2]] / 0.5))); nv = max(1, int(np.ceil(sz[ax[1]] / 0.5)))
                ok = (u >= 0) & (u < nu) & (v >= 0) & (v < nv)
                cells = len(set(zip(u[ok].astype(int).tolist(), v[ok].astype(int).tolist())))
                rec["cover"] = float(cells / (nu * nv))
                rec["n_frames"] = int(len(np.unique(F[idx])))

                fr = F[idx]; al = loc[:, ax[2]]; ext = []
                for f in np.unique(fr):
                    mm = fr == f
                    if mm.sum() >= 20: ext.append(np.percentile(al[mm], 97) - np.percentile(al[mm], 3))
                rec["frame_ext_med"] = float(np.median(ext)) if ext else None
                rec["frame_ext_max"] = float(np.max(ext)) if ext else None

                rec["n_below"] = None
            else:
                rec.update(n_lab=0, lab=[0] * 19, pz=None, pthick=None, inten=None, inten_p90=None, cover=0.0, n_frames=0)
            rows.append(rec)
    json.dump(dict(key=a.key, scene=a.scene, n_pts=int(len(X)), parts=rows), open(a.out, "w"))
    print(a.key, len(rows), "parts")

if __name__ == "__main__":
    main()
