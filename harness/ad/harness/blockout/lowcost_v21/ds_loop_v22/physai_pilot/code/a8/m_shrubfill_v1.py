

import argparse, json, os, sys
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
sys.path.insert(0, f"{PP}/code/a6"); import m_reclass_a6_v7 as M
sys.path.insert(0, f"{PP}/code/road45"); import r45_common as RC
T = json.load(open(f"{PP}/code/a8/thr_shrub.json")); HMAX, HMIN, ZLO = T["hmax"], T["hmin"], T["zlo"]
EGO_HW = 1.2

def inside_any(P, S, pad=0.3):
    m = np.zeros(len(P), bool)
    for o in S["objects"]:
        if "poly" in o: continue
        for p in o.get("parts") or o.get("boxes") or []:
            if "center" not in p or "size" not in p or p.get("frame", -1) not in (-1, None): continue
            c = np.array(p["center"], float); sz = np.abs(np.array(p["size"], float)); R = np.array(p.get("R", M.EYE), float)
            r = np.linalg.norm(sz) / 2 + pad
            near = (np.abs(P[:, 0] - c[0]) < r) & (np.abs(P[:, 1] - c[1]) < r)
            if not near.any(): continue
            loc = (P[near] - c) @ R
            m[np.flatnonzero(near)[np.all(np.abs(loc) <= sz / 2 + pad, axis=1)]] = True
    return m

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.scene)); z = np.load(f"{PP}/a6/pts/{a.key}.npz")
    X, L = z["X"].astype(np.float64), z["L"]
    road = M.road_mask(S); G = M.AdrefGround(a.key); GS = M.FeetGround(S, G)
    ego = RC.ego_track(RC.seq_of(a.key))
    v = L == 8; P = X[v]; zag = P[:, 2] - G(P[:, :2])
    keep = (zag > ZLO) & (zag < HMAX)
    d, _ = cKDTree(ego[:, :2]).query(P[:, :2]); keep &= d < 50
    seg = np.linalg.norm(np.diff(ego[:, :2], axis=0), axis=1); dense = [ego[0, :2]]
    for i in range(len(seg)):
        n_ = max(1, int(np.ceil(seg[i] / 0.25))); dense += [ego[i, :2] + (ego[i + 1, :2] - ego[i, :2]) * (j + 1) / n_ for j in range(n_)]
    EGOT = cKDTree(np.array(dense))
    P, zag = P[keep], zag[keep]
    ins = inside_any(P, S); P, zag = P[~ins], zag[~ins]
    out = dict(key=a.key, thr=T, n_veg_unexplained=int(len(P)), clusters=0, shrubs=0, hedges=0, skipped_road=0, skipped_path=0, skipped_low=0)
    new = []
    if len(P) >= 30:
        lo = P[:, :2].min(0); g = np.floor((P[:, :2] - lo) / 1.0).astype(int)
        occ = np.zeros(g.max(0) + 1, int); np.add.at(occ, (g[:, 0], g[:, 1]), 1)
        lab, n = ndimage.label(occ >= 3); pl = lab[g[:, 0], g[:, 1]]
        for ci in range(1, n + 1):
            m = pl == ci
            if m.sum() < 30 or (lab == ci).sum() < 2: continue
            out["clusters"] += 1; Q = P[m]; zq = zag[m]
            xy0 = Q[:, :2].mean(0); w, V = np.linalg.eigh(np.cov((Q[:, :2] - xy0).T)); ax = V[:, 1]; pe = np.array([-ax[1], ax[0]])
            al = (Q[:, :2] - xy0) @ ax; a0, a1 = np.percentile(al, [3, 97]); span = a1 - a0
            Hc = max(float(np.percentile(zq, 97)), 1e-3)
            nseg = max(1, int(round(span / Hc)))
            for k in range(nseg):
                s0, s1 = a0 + k * span / nseg, a0 + (k + 1) * span / nseg
                mk = (al >= s0) & (al <= s1)
                if mk.sum() < 15: continue
                Pk = Q[mk]; zk = zq[mk]
                ac = (Pk[:, :2] - xy0) @ ax; cr = (Pk[:, :2] - xy0) @ pe
                b0, b1 = np.percentile(ac, [3, 97]); c0, c1 = np.percentile(cr, [5, 95])
                ln = float(max(b1 - b0, 0.3)); wd = float(max(c1 - c0, 0.3))
                xy = xy0 + ax * (b0 + b1) / 2 + pe * (c0 + c1) / 2
                if road is not None and road(xy): out["skipped_road"] += 1; continue
                h = float(np.percentile(zk, 97))
                if h < HMIN: out["skipped_low"] += 1; continue

                dpath = float(EGOT.query(xy)[0]); r0 = 0.5 * max(ln, wd)
                if dpath < EGO_HW + 0.3: out["skipped_path"] += 1; continue
                if dpath - r0 < EGO_HW:
                    r1 = dpath - EGO_HW - 0.1
                    if r1 < 0.5 * r0 or r1 < 0.3: out["skipped_path"] += 1; continue
                    sc_ = r1 / r0; ln *= sc_; wd *= sc_
                g0 = float(GS(xy)[0]); Rz = [[float(ax[0]), float(-ax[1]), 0.0], [float(ax[1]), float(ax[0]), 0.0], [0.0, 0.0, 1.0]]
                tid = f"a8sf_{ci}_{k}"
                if ln > 2.5 * max(wd, 1.0):
                    cat, part = "hedge", dict(shape="box", center=[*xy, g0 + h / 2 - 0.05], size=[ln, wd, h], R=Rz, rgb=M.TREE_RGB, role="crown")
                    out["hedges"] += 1
                else:
                    cat, part = "shrub", dict(shape="ell", center=[*xy, g0 + h / 2], size=[ln, wd, h], R=Rz, rgb=M.TREE_RGB, role="crown")
                    out["shrubs"] += 1
                new.append(dict(id=tid, category=cat, kind="static", boxes=[dict(frame=-1, center=part["center"], size=part["size"], R=Rz)], parts=[part],
                                provenance=dict(a8_shrubfill=f"{int(mk.sum())} unexplained photo-vegetation LiDAR points {ZLO}-{HMAX} m above ground; body ground..p97 height")))
    S["objects"] += new
    json.dump(out, open(f"{a.out}/shrubfill.json", "w"), indent=1); json.dump(S, open(f"{a.out}/scene.json", "w")); print(out)

if __name__ == "__main__":
    main()
