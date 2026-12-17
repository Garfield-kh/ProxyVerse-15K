

import argparse, json, os, sys, math
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
sys.path.insert(0, f"{PP}/code/a6"); import m_reclass_a6_v7 as M
sys.path.insert(0, f"{PP}/code/road45"); import r45_common as RC
sys.path.insert(0, f"{PP}/code/a8"); from m_shrubfill_v1 import inside_any
ZLO, ZHI, RPATH, CELL, NCOL, LMIN, LMAX, PLANE, NPTS = 2.0, 15.0, 40.0, 0.5, 5, 8.0, 30.0, 0.35, 30

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    T = json.load(open(f"{PP}/code/a7/gold_thick.json")); TH = float(T["fence_t_p50"])
    S = json.load(open(a.scene)); X = np.load(f"{PP}/a6/pts/{a.key}.npz")["X"].astype(np.float64)
    G = M.AdrefGround(a.key); ego = RC.ego_track(RC.seq_of(a.key))
    d, _ = cKDTree(ego[:, :2]).query(X[:, :2]); X = X[d < RPATH]
    zag = X[:, 2] - G(X[:, :2]); m = (zag > ZLO) & (zag < ZHI); X, zag = X[m], zag[m]

    S_nv = dict(S, objects=[o for o in S["objects"] if o.get("category") not in ("tree", "shrub", "hedge", "palm tree", "palm", "vegetation", "bush", "plant")])
    ins = inside_any(X, S_nv); X, zag = X[~ins], zag[~ins]
    log = dict(key=a.key, n_pts=int(len(X)), comps=0, pieces=0, walls=0, rej=dict(short=0, plane=0, few=0), items=[])
    new = []
    if len(X) >= NPTS:
        lo = X[:, :2].min(0); g = np.floor((X[:, :2] - lo) / CELL).astype(int)
        occ = np.zeros(g.max(0) + 1, int); np.add.at(occ, (g[:, 0], g[:, 1]), 1)
        occm = occ >= NCOL

        labc, n = ndimage.label(ndimage.binary_closing(occm, structure=np.ones((3, 3)), iterations=2) | occm, structure=np.ones((3, 3)))
        lab = np.where(occm, labc, 0); pl = lab[g[:, 0], g[:, 1]]
        for ci in range(1, n + 1):
            mm = pl == ci
            if mm.sum() < NPTS: continue
            log["comps"] += 1; Q = X[mm]; zq = zag[mm]
            c0 = Q[:, :2].mean(0); w, V = np.linalg.eigh(np.cov((Q[:, :2] - c0).T)); ax = V[:, 1]
            al = (Q[:, :2] - c0) @ ax; a0, a1 = np.percentile(al, [2, 98]); span = a1 - a0
            if span < LMIN: log["rej"]["short"] += 1; continue
            nseg = max(1, int(math.ceil(span / LMAX)))
            for k in range(nseg):
                s0, s1 = a0 + k * span / nseg, a0 + (k + 1) * span / nseg; mk = (al >= s0) & (al <= s1)
                if mk.sum() < NPTS: log["rej"]["few"] += 1; continue
                P2 = Q[mk]; z2 = zq[mk]; c = P2[:, :2].mean(0); w2, V2 = np.linalg.eigh(np.cov((P2[:, :2] - c).T)); u = V2[:, 1]; nrm = np.array([-u[1], u[0]])
                aa = (P2[:, :2] - c) @ u; b0, b1 = np.percentile(aa, [2, 98]); L = b1 - b0
                if L < LMIN: log["rej"]["short"] += 1; continue

                dn = (P2[:, :2] - c) @ nrm; low = z2 <= np.median(z2); off = float(np.median(dn[low]))
                on = np.abs(dn - off) <= PLANE
                if on[low].mean() < 0.5 or on.sum() < NPTS: log["rej"]["plane"] += 1; continue
                aa = (P2[on, :2] - c) @ u; b0, b1 = np.percentile(aa, [2, 98]); L = b1 - b0
                if L < LMIN: log["rej"]["short"] += 1; continue
                log["pieces"] += 1
                ctr = c + u * (b0 + b1) / 2 + nrm * off; g0 = float(G(ctr)[0])

                zo = z2[on]; eb = np.arange(ZLO, zo.max() + 0.5, 0.25); hc, _ = np.histogram(zo, eb); med = np.median(hc[hc > 0]) if (hc > 0).any() else 0
                top = ZLO
                for bi_, v_ in enumerate(hc):
                    if v_ < 0.3 * med: break
                    top = eb[bi_ + 1]
                h = float(min(top, np.percentile(zo, 97)))

                if top < ZLO + 0.5: log["rej"].setdefault("no_base", 0); log["rej"]["no_base"] += 1; log["pieces"] -= 1; continue

                from shapely.geometry import LineString as _LS, Polygon as _PG
                _cs = [ctr + u * aL * L / 2 + nrm * aT * TH / 2 for aL in (-1, 1) for aT in (-1, 1)]
                if _PG([_cs[0], _cs[1], _cs[3], _cs[2]]).buffer(0).intersects(_LS(ego[:, :2]).buffer(1.2)):
                    log["rej"].setdefault("ego", 0); log["rej"]["ego"] += 1; log["pieces"] -= 1; continue
                ang = math.atan2(u[1], u[0]); R = [[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]]
                part = dict(shape="box", center=[float(ctr[0]), float(ctr[1]), g0 + h / 2], size=[float(L), TH, float(h)], R=R, role="body")
                new.append(dict(id=f"a9wf_{ci}_{k}", category="wall", kind="static", parts=[part], boxes=[dict(frame=-1, center=part["center"], size=part["size"], R=R)],
                                provenance=dict(a9_wall_fill=f"{int(mk.sum())} unexplained LiDAR returns {ZLO}-{ZHI} m above ground on a vertical plane (p90 off-plane <= {PLANE} m); {L:.1f} m long, {h:.1f} m tall")))
                log["walls"] += 1; log["items"].append(dict(id=new[-1]["id"], L=round(float(L), 1), h=round(h, 1), n=int(mk.sum())))
    S["objects"] += new
    json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/wall_fill.json", "w"), indent=1)
    print({k: log[k] for k in ("n_pts", "comps", "pieces", "walls", "rej")}, sorted(log["items"], key=lambda x: -x["L"])[:8])

if __name__ == "__main__":
    main()
