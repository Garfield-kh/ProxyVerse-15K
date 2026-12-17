#!/usr/bin/env python3
"""seq-level wrapper for code/labelpack/tc_v17/pose_tc_v17.py (UNCHANGED, imported).
Only difference from pose_tc_v17.main(): ds may carry a path prefix (e.g. "_seqrun_v19/spatialvid", "_tc_v17b_seq_v22/oxview")
so the weak/AD switch uses the dataset name (last path part / meta.dataset) instead of the raw ds string.
POSE_V2_OUT must point at the run that holds h3r_raw/<ds>/<clip>.npz and weak/mh_raw/<ds>/<clip>.npz.
python pose_tc_v17_seq.py --list LIST [--stage inter|write|all] --calib labels/_pose_v2_v16/calib/calib_v2.json
"""
import os, sys, json, time, pickle, argparse
P = (__import__("os").environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/labelpack/tc_v17")
import pose_tc_v17 as PT


def dsname(ds, clip):
    m = f"{PT.LB}/{ds}/{clip}/meta.json"
    try:
        return json.load(open(m)).get("dataset") or ds.split("/")[-1]
    except Exception:
        return ds.split("/")[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--stage", default="all")
    ap.add_argument("--calib", default=f"{P}/labels/_pose_v2_v16/calib/calib_v2.json")
    a = ap.parse_args()
    items = [l.split()[:2] for l in open(a.list) if l.strip()]
    cal = PT.PV.jload(a.calib); fk, body = PT.PV.FK(), PT.PV.Body()
    for ds, clip in items:
        t0 = time.time()
        os.makedirs(f"{PT.OUT}/inter/{ds}", exist_ok=True)
        pk = f"{PT.OUT}/inter/{ds}/{clip}.pkl"
        weak = dsname(ds, clip) in ("dl3dv", "spatialvid", "oxspires")
        try:
            if a.stage in ("inter", "all"):
                I = PT.inter_weak(ds, clip, fk, body) if weak else PT.inter_ad(ds, clip, fk, body)
                pickle.dump(I, open(pk, "wb"))
            if a.stage in ("write", "all"):
                I = pickle.load(open(pk, "rb"))
                if weak:
                    PT.mh_raw_path(ds, clip); s = PT.WV.write_clip(I, cal, 110)
                else:
                    s, _ = PT.PV.write_clip(I, cal)
                print(ds, clip, "strict", I["tc_v17"]["n_strict"], "track_filled", I["tc_v17"]["n_track_filled"],
                      json.dumps(s.get("tiers") if isinstance(s, dict) else s)[:300], round(time.time() - t0, 1), flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAIL", ds, clip, e, flush=True)


if __name__ == "__main__":
    main()
