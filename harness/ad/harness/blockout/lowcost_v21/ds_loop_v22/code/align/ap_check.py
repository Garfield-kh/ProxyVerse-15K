#!/usr/bin/env python
"""align_post copy of fix_all_v2_v21/check_v2.py: same checks (reg cells / dz / marks / lost / far feet), but the two scenes
are arguments (delivered-equivalent 'dl' = the input scene, 'v2' = input + fix_ground_v2 chain) and the v1 column is dropped.
Functions marks / ground_only / feet are imported from the original file unchanged.
  python ap_check.py --key KEY --dl SCENE --v2 SCENE --out JSON"""
import os
import argparse, json, sys
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/fix_all_v2_v21'))
import v2common as V
import gf_common as C
import check_v2 as CK


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--dl", required=True); ap.add_argument("--v2", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args(); k = a.key; ds = k.split("_")[0]
    G = np.load(f"{C.adref_dir(k)}/ground.npz")["G"].astype(np.float64)
    S = dict(delivered=V.jl(a.dl), v2=V.jl(a.v2))
    gvs = {t: V.GroundV(s) for t, s in S.items()}; LM = V.layer_mask(gvs["delivered"], G); cells = {t: V.cell_dz(g, G, lmask=LM) for t, g in gvs.items()}
    nmin = V.NMIN_DS[ds]; r = dict(key=k, dl=a.dl, v2_scene=a.v2, rule=dict(V.REG, nmin=nmin, layer="points within 1 m of the delivered surface where >= 5 such"))
    zd = gvs["delivered"].z(G[:, :2])
    for t in ("delivered", "v2"):
        c = cells[t]; m = (c["n"] >= nmin) & np.isfinite(c["dz"]); a_ = np.abs(c["dz"][m])
        r[t] = dict(dz_p50_cm=round(float(np.median(a_)) * 100, 2) if len(a_) else None, dz_p90_cm=round(float(np.percentile(a_, 90)) * 100, 2) if len(a_) else None,
                    cells=int(m.sum()), cells_ge10cm=int((a_ >= 0.10).sum()), marks=CK.marks(S[t], V.GroundV(CK.ground_only(S[t]))))
        if t != "delivered":
            reg = V.regress(cells["delivered"], c, dict(nmin=nmin)); r[t]["reg_cells"] = int(reg.sum()); r[t]["worse10_cells"] = int(V.worse(cells["delivered"], c, dict(nmin=nmin)).sum())
            r[t]["reg_list"] = [(tuple(((c["ij"][n] + 0.5) * 5.0).round(1).tolist()), round(float(c["dz"][n]) * 100, 1), round(float(cells["delivered"]["dz"][n]) * 100, 1)) for n in np.nonzero(reg)[0][:10]]
            zn = gvs[t].z(G[:, :2]); r[t]["lidar_pts_lost_surface"] = round(float((np.isfinite(zd) & ~np.isfinite(zn)).mean()), 5)
        r[t]["far_feet"] = CK.feet(S[t], gvs[t], G)
    json.dump(r, open(a.out, "w"), indent=1, default=float)
    print(k, "reg v2", r["v2"]["reg_cells"], "dz p90 d/v2", r["delivered"]["dz_p90_cm"], r["v2"]["dz_p90_cm"], "marks below d/v2", r["delivered"]["marks"]["below"], r["v2"]["marks"]["below"], flush=True)


if __name__ == "__main__":
    main()
