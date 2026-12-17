#!/usr/bin/env python
"""fix_all_v2_v21 extra checks on the final scene (delivered / v1 / v2 side by side) -> <key>/check_v2.json
  reg   : regression cells (v2common.REG, nmin per dataset NMIN_DS, same-layer points): delivered |dz| <= 5 cm & new |dz| >= 10 cm   -> must be 0
  dz    : per-cell |dz| p50 / p90 (cells >= nmin LiDAR pts), cells >= 10 cm
  marks : marking / crosswalk vertices >= 5 mm above the highest ground plane under them                    -> must be 0 below
  lost  : LiDAR ground points that have a delivered ground surface but none in the new version
  feet  : people whose GT box bottom is consistent over >= 10 frames (IQR <= 0.15 m) and have no LiDAR within 3 m (far): median
          (GT bottom - ground under them) -- soft evidence only, reported, never fed back into the ground
  python check_v2.py --key KEY"""
import argparse, json, os, sys
import numpy as np
import shapely
from shapely.geometry import Polygon
from scipy.spatial import cKDTree
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/fix_all_v2_v21'))
import v2common as V
import gf_common as C


def marks(sc, gv):
    n = bad = 0; worst = []
    for o in sc["objects"]:
        if "poly" in o and o.get("category") in ("marking", "crosswalk"):
            m, _ = V.mark_margin(np.asarray(o["poly"], float), gv); n += 1
            if m is not None and m < 0.005:
                bad += 1; worst.append((o.get("id"), round(m, 3)))
    return dict(n=n, below=bad, worst=sorted(worst, key=lambda t: t[1])[:8])


def ground_only(sc):
    return [o for o in sc["objects"] if "poly" in o and V.is_ground(o.get("category", "")) and o.get("category") not in ("crosswalk",)]


def feet(sc, gv, G):
    kG = cKDTree(G[:, :2]); out = []
    for o in sc["objects"]:
        c = str(o.get("category", "")).lower()
        if not (("person" in c or "pedestrian" in c) and "boxes" in o):
            continue
        bt, xy = [], []
        for b in o["boxes"]:
            R = np.asarray(b["R"], float); sz = np.abs(np.asarray(b["size"], float)); cc = np.asarray(b["center"], float)
            bt.append(cc[2] - 0.5 * np.abs(R[2]) @ sz); xy.append(cc[:2])
        if len(bt) < 10:
            continue
        bt = np.array(bt); xy = np.array(xy); far = kG.query(xy)[0] > 3.0
        if far.sum() < 10:
            continue
        iqr = np.subtract(*np.percentile(bt[far], [75, 25]))
        if iqr > 0.15:
            continue
        zg = gv.z(xy[far]); ok = np.isfinite(zg)
        if ok.sum() >= 10:
            out.append(dict(id=o.get("id"), n=int(ok.sum()), gap_m=round(float(np.median(bt[far][ok] - zg[ok])), 3)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); a = ap.parse_args(); k = a.key; ds = k.split("_")[0]
    G = np.load(f"{C.adref_dir(k)}/ground.npz")["G"].astype(np.float64)
    src_d = f"{V.O1}/{k}/src_v2far/scene.json" if os.path.exists(f"{V.O1}/{k}/src_v2far/scene.json") else C.delivered(k)
    S = dict(delivered=V.jl(src_d), v1=V.jl(f"{V.O1}/{k}/scene.json"), v2=V.jl(f"{V.O2}/{k}/scene.json"))
    gvs = {t: V.GroundV(s) for t, s in S.items()}; LM = V.layer_mask(gvs["delivered"], G); cells = {t: V.cell_dz(g, G, lmask=LM) for t, g in gvs.items()}
    nmin = V.NMIN_DS[ds]; r = dict(key=k, rule=dict(V.REG, nmin=nmin, layer="points within 1 m of the delivered surface where >= 5 such"))
    zd = gvs["delivered"].z(G[:, :2])
    for t in ("delivered", "v1", "v2"):
        c = cells[t]; m = (c["n"] >= nmin) & np.isfinite(c["dz"]); a_ = np.abs(c["dz"][m])
        r[t] = dict(dz_p50_cm=round(float(np.median(a_)) * 100, 2), dz_p90_cm=round(float(np.percentile(a_, 90)) * 100, 2), cells=int(m.sum()), cells_ge10cm=int((a_ >= 0.10).sum()),
                    marks=marks(S[t], V.GroundV(ground_only(S[t]))))
        if t != "delivered":
            reg = V.regress(cells["delivered"], c, dict(nmin=nmin)); r[t]["reg_cells"] = int(reg.sum()); r[t]["worse10_cells"] = int(V.worse(cells["delivered"], c, dict(nmin=nmin)).sum())
            r[t]["reg_list"] = [(tuple(((c["ij"][n] + 0.5) * 5.0).round(1).tolist()), round(float(c["dz"][n]) * 100, 1), round(float(cells["delivered"]["dz"][n]) * 100, 1)) for n in np.nonzero(reg)[0][:10]]
            zn = gvs[t].z(G[:, :2]); r[t]["lidar_pts_lost_surface"] = round(float((np.isfinite(zd) & ~np.isfinite(zn)).mean()), 5)
        r[t]["far_feet"] = feet(S[t], gvs[t], G)
    json.dump(r, open(f"{V.O2}/{k}/check_v2.json", "w"), indent=1, default=float)
    print(k, "reg v1/v2", r["v1"]["reg_cells"], r["v2"]["reg_cells"], "dz p90 d/v1/v2", r["delivered"]["dz_p90_cm"], r["v1"]["dz_p90_cm"], r["v2"]["dz_p90_cm"],
          "marks below d/v1/v2", r["delivered"]["marks"]["below"], r["v1"]["marks"]["below"], r["v2"]["marks"]["below"], flush=True)


if __name__ == "__main__":
    main()
