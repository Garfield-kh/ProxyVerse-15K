#!/usr/bin/env python
"""gm_counts (GM task B): detector counts for one scene (run with GOLD_CAMS=all so every detector reads the 360 evidence; the SV base
and the GM version are counted with the same code).
  GOLD_CAMS=all python gm_counts.py --key K --scene S --out OUT.json
SIDE_BLD_MISSING      sv_sidebld.detect (facades seen by side / back cameras with nothing in the scene; _seg = Waymo lidar_seg building;
                      _sem360 = 360 semantics building majority, the mat360.seeds360 rule)
CROWN_OVER360         sv_crown360.detect (crowns the 360 vegetation cloud would cap)
VEH_FLOAT / VEH_SINK  vehicles (static box, or per-frame track boxes every 5th frame, median) whose box bottom is > 0.3 m above / below
                      the 360 LiDAR ground (f16_ground.LidarGround on points_static_sem360: 10th pct of ground-class points within 2 m)
VEH_BLD / VEH_VEH     sv_vehcheck.check pairs
CURB_GAP / CURB_SAW   m_curb_gap.analyse"""
import argparse, json, os, sys
import numpy as np
V = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3')
for p in (f"{V}/sv_v25", f"{V}/exp_v24/final121_v2/f16v2", f"{V}/exp_v24/final121_v2/modules", f"{V}/checks"):
    sys.path.insert(0, p)


def veh_ground(key, S):
    import sv_common as C, f16_ground as FG
    LG = FG.LidarGround(key); fl = sk = n = 0; rows = []
    for o in S["objects"]:
        if not C.is_vehicle_obj(o) or not o.get("boxes"):
            continue
        bx = o["boxes"] if len(o["boxes"]) == 1 else o["boxes"][::5]; d = []
        for b in bx:
            c = np.asarray(b["center"], float); s = np.abs(np.asarray(b["size"], float)); g = LG.lg(c[:2])
            if g is not None:
                d.append(c[2] - s[2] / 2 - g)
        if not d:
            continue
        n += 1; m = float(np.median(d))
        if m > 0.3:
            fl += 1; rows.append((o["id"], round(m, 2)))
        elif m < -0.3:
            sk += 1; rows.append((o["id"], round(m, 2)))
    return dict(VEH_GROUND_checked=n, VEH_FLOAT=fl, VEH_SINK=sk, veh_ground_rows=rows[:40])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); k = a.key; S = json.load(open(a.scene)); out = dict(key=k, scene=a.scene, cams=os.environ.get("GOLD_CAMS", "front"))
    try:
        import sv_sidebld as SB
        d, LD = SB.detect(k, S); out.update(SIDE_BLD_MISSING=d["SIDE_BLD_MISSING"], SIDE_BLD_MISSING_seg=d["SIDE_BLD_MISSING_seg"], side_len_m=d["length_m"])
        sys.path.insert(0, f"{V}/gm_360"); import mat360 as M
        _, rp = M.seeds360(k, S, LD); bs = [r for r in rp if r.get("result") == "seeded"]
        out.update(SIDE_BLD_MISSING_sem360=len(bs), side_sem360_len_m=round(sum(r["L"] for r in bs), 1))
    except Exception as e:
        out["side_err"] = repr(e)[:200]
    try:
        import sv_crown360 as CR
        out["CROWN_OVER360"] = len(CR.detect(S, k))
    except Exception as e:
        out["crown_err"] = repr(e)[:200]
    try:
        out.update(veh_ground(k, S))
    except Exception as e:
        out["vg_err"] = repr(e)[:200]
    try:
        import sv_vehcheck as VC
        c = VC.check(S)["counts"]; out.update(VEH_BLD=c["VEH_BLD_pairs"], VEH_VEH=c["VEH_VEH_pairs"])
    except Exception as e:
        out["vc_err"] = repr(e)[:200]
    try:
        import m_curb_gap as CG
        comps = CG.analyse(S)[0]; out.update(CURB_GAP=len(comps), CURB_GAP_m2=round(sum(c["area"] for c in comps), 1))
    except Exception as e:
        out["curb_err"] = repr(e)[:200]
    json.dump(out, open(a.out, "w"), indent=1, default=str); print(json.dumps({kk: v for kk, v in out.items() if kk not in ("veh_ground_rows",)}, default=str)[:600])


if __name__ == "__main__":
    main()
