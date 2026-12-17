

import argparse, json, os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m_reclass_a6_v5 as M
sys.path.insert(0, f"{M.PP}/code/road45"); import r45_common as RC

def inside_any(P, S):
    m = np.zeros(len(P), bool)
    for o in S["objects"]:
        cat = o.get("category")
        if cat in ("tree", "shrub", "hedge"): pad = 1.0
        elif cat in ("building", "wall", "fence", "guardrail", "sign", "pole", "street lamp"): pad = 0.5
        else: continue
        for p in o.get("parts", []):
            if "center" not in p: continue
            c = np.array(p["center"], float); sz = np.array(p["size"], float); R = np.array(p.get("R", M.EYE), float)
            r = np.linalg.norm(sz) / 2 + pad
            near = np.abs(P[:, 0] - c[0]) < r
            near &= np.abs(P[:, 1] - c[1]) < r
            if not near.any(): continue
            loc = (P[near] - c) @ R
            m[np.flatnonzero(near)[np.all(np.abs(loc) <= sz / 2 + pad, axis=1)]] = True
    return m

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.scene)); z = np.load(f"{M.PP}/a6/pts/{a.key}.npz")
    X, L = z["X"].astype(np.float64), z["L"]
    G = M.Ground(X, L); road = M.road_mask(S); GS = M.SceneGround(S, G)
    ego = RC.ego_track(RC.seq_of(a.key))
    v = L == 8; P = X[v]; zag = P[:, 2] - G(P[:, :2])
    keep = (zag > 2.0) & (zag < 40)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(ego[:, :2]).query(P[:, :2]); keep &= d < 50
    P, zag = P[keep], zag[keep]
    ins = inside_any(P, S); P, zag = P[~ins], zag[~ins]
    out = dict(key=a.key, n_veg_unexplained=int(len(P)), clusters=0, trees=0, skipped_road=0)
    new = []
    if len(P) >= 30:
        lo = P[:, :2].min(0); g = np.floor((P[:, :2] - lo) / 1.0).astype(int)
        occ = np.zeros(g.max(0) + 1, int); np.add.at(occ, (g[:, 0], g[:, 1]), 1)
        lab, n = ndimage.label(occ >= 3)
        pl = lab[g[:, 0], g[:, 1]]
        for ci in range(1, n + 1):
            m = pl == ci
            if m.sum() < 30 or (lab == ci).sum() < 2: continue
            out["clusters"] += 1
            Q = P[m]; zq = zag[m]
            xy0 = Q[:, :2].mean(0); C = np.cov((Q[:, :2] - xy0).T); w, V = np.linalg.eigh(C); ax = V[:, 1]
            al = (Q[:, :2] - xy0) @ ax; a0, a1 = np.percentile(al, [3, 97]); span = a1 - a0
            Hc = np.percentile(zq, 97) - np.percentile(zq, 10)
            nseg = max(1, int(round(span / max(Hc, 1e-3))))
            for k in range(nseg):
                s0, s1 = a0 + k * span / nseg, a0 + (k + 1) * span / nseg
                mk = (al >= s0) & (al <= s1)
                if mk.sum() < 15: continue
                Pk = Q[mk]; zk = zq[mk]; pv = np.array([-ax[1], ax[0]])
                uu = (Pk[:, :2] - xy0) @ ax; vv = (Pk[:, :2] - xy0) @ pv
                u0, u1 = np.percentile(uu, [5, 95]); v0, v1 = np.percentile(vv, [5, 95])
                xy = xy0 + ax * (u0 + u1) / 2 + pv * (v0 + v1) / 2
                if road is not None and road(xy): out["skipped_road"] += 1; continue
                dl = float(max(u1 - u0, 0.5)); dw = float(max(v1 - v0, 0.5))
                tk = float(np.percentile(zk, 97)); bk = float(np.percentile(zk, 10)); hc = tk - bk
                if hc < 0.5: continue
                g0 = float(GS(xy)[0]); tid = f"a6tf_{ci}_{k}"; tw = max(0.1 * min(dl, dw), 0.2)
                Rz = np.array([[ax[0], -ax[1], 0], [ax[1], ax[0], 0], [0, 0, 1.0]]).tolist()
                new.append(dict(id=tid, category="tree", kind="static",
                                boxes=[dict(frame=-1, center=[*xy, g0 + tk / 2], size=[dl, dw, tk], R=Rz)],
                                parts=[dict(shape="cyl", center=[*xy, g0 + bk / 2 + 0.05], size=[tw, tw, bk + 0.2], R=M.EYE, rgb=M.TRUNK_RGB, role="trunk", axis=2),
                                       dict(shape="ell", center=[*xy, g0 + bk + hc / 2], size=[dl, dw, hc], R=Rz, rgb=M.TREE_RGB, role="crown")],
                obj_tmpl=dict(version="a6_treefill", family="tree", items=[dict(item=tid, template="tree.broadleaf", how="A6 TREE_FILL: unexplained photo-vegetation LiDAR cluster", n_pts=int(mk.sum()))]),
                                provenance=dict(a6_treefill="crown = photo-vegetation LiDAR points (p10-p97 height, p5-p95 extent along/across); trunk foot on scene ground")))
    out["trees"] = len(new)
    S["objects"] += new
    json.dump(out, open(f"{a.out}/treefill.json", "w"), indent=1); json.dump(S, open(f"{a.out}/scene.json", "w")); print(out)

if __name__ == "__main__":
    main()
