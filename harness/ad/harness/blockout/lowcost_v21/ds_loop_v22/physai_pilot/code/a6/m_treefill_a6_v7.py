

import argparse, json, os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m_reclass_a6_v7 as M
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

EGO_HW = 1.2; EGOT = None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.scene)); z = np.load(f"{M.PP}/a6/pts/{a.key}.npz")
    X, L = z["X"].astype(np.float64), z["L"]
    road = M.road_mask(S); G = M.AdrefGround(a.key); GS = M.FeetGround(S, G)
    ego = RC.ego_track(RC.seq_of(a.key))
    v = L == 8; P = X[v]; zag = P[:, 2] - G(P[:, :2])
    keep = (zag > 2.0) & (zag < 40)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(ego[:, :2]).query(P[:, :2]); keep &= d < 50
    seg = np.linalg.norm(np.diff(ego[:, :2], axis=0), axis=1); dense = [ego[0, :2]]
    for i in range(len(seg)):
        n_ = max(1, int(np.ceil(seg[i] / 0.25))); dense += [ego[i, :2] + (ego[i + 1, :2] - ego[i, :2]) * (j + 1) / n_ for j in range(n_)]
    global EGOT; EGOT = cKDTree(np.array(dense))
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
                Pk = Q[mk]; zk = zq[mk]; xy = np.median(Pk[:, :2], 0)
                if road is not None and road(xy): out["skipped_road"] += 1; continue
                rad = float(np.percentile(np.linalg.norm(Pk[:, :2] - xy, axis=1), 90)); dia = max(2 * rad, 0.5)

                dpath = float(EGOT.query(xy)[0]); r0 = dia / 2
                if dpath < EGO_HW + 0.3: out["skipped_path"] = out.get("skipped_path", 0) + 1; continue
                if dpath - r0 < EGO_HW + 0.5 and float(np.percentile(zk, 10)) <= 4.5 + 0.5:
                    r1 = dpath - EGO_HW - 0.5
                    if r1 < 0.5 * r0 or r1 < 0.3: out["skipped_path"] = out.get("skipped_path", 0) + 1; continue
                    dia = 2 * r1
                tk = float(np.percentile(zk, 97)); bk = float(np.percentile(zk, 10)); hc = tk - bk
                if hc < 0.5: continue
                g0 = float(GS(xy)[0]); tid = f"a6tf_{ci}_{k}"; tw = max(0.1 * dia, 0.2)
                new.append(dict(id=tid, category="tree", kind="static",
                                boxes=[dict(frame=-1, center=[*xy, g0 + tk / 2], size=[dia, dia, tk], R=M.EYE)],
                                parts=[dict(shape="cyl", center=[*xy, g0 + bk / 2 + 0.05], size=[tw, tw, bk + 0.2], R=M.EYE, rgb=M.TRUNK_RGB, role="trunk", axis=2),
                                       dict(shape="ell", center=[*xy, g0 + bk + hc / 2], size=[dia, dia, hc], R=M.EYE, rgb=M.TREE_RGB, role="crown")],
                                obj_tmpl=dict(version="a6_treefill", family="tree", items=[dict(item=tid, template="tree.broadleaf", how="A6 TREE_FILL: unexplained photo-vegetation LiDAR cluster", n_pts=int(mk.sum()))]),
                                provenance=dict(a6_treefill="crown = photo-vegetation LiDAR points (p10-p97 height, p90 radius); trunk foot on LiDAR ground")))
    out["trees"] = len(new)
    S["objects"] += new
    json.dump(out, open(f"{a.out}/treefill.json", "w"), indent=1); json.dump(S, open(f"{a.out}/scene.json", "w")); print(out)

if __name__ == "__main__":
    main()
