

import argparse, collections, copy, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_common as C
sys.path.insert(0, C.F16)
import f16_post as FP

CODE_VERSION = "sv_crown360_v25a"
VEG_SEG = {"waymo": (15,)}

def load_pts360(key):
    ds = key.split("_")[0]; base = FP.load_pts(key)
    f = f"{FP.STG}/{key}/materials/points.npz"
    if not os.path.exists(f) or ds not in VEG_SEG:
        return base, dict(n360=0, why="no_360_seg")
    d = np.load(f); seg = d["lidar_seg"].astype(int); m = seg >= 0
    if not m.any():
        return base, dict(n360=0, why="no_360_seg")
    X2 = d["P"][m].astype(np.float64); v2 = np.isin(seg[m], VEG_SEG[ds])
    if base is None:
        X, veg = X2, v2
    else:
        X = np.vstack([base["X"], X2]); veg = np.concatenate([base["veg"], v2])
    from scipy.spatial import cKDTree
    return dict(X=X, veg=veg, kd=cKDTree(X[:, :2])), dict(n360=int(m.sum()), n360_veg=int(v2.sum()))

def _run(S, pts):
    log = []
    for o in S["objects"]:
        if not FP.static(o) or FP.cat(o) not in FP.VEG:
            continue
        FP.crown_cap(o, pts, log)
    S["objects"] = [o for o in S["objects"] if not o.pop("_f16_not_tree", False)]
    return log

def fix(S, key, pts=None):
    t0 = time.time()
    if pts is None:
        pts, info = load_pts360(key)
    else:
        info = {}
    S1 = copy.deepcopy(S)
    if info.get("why") == "no_360_seg":
        return S1, dict(summary=dict(key=key, code=CODE_VERSION, changed=False, n_changed=0, **info, secs=round(time.time() - t0, 1)), log=[])
    log = _run(S1, pts)
    act = collections.Counter(x["action"] for x in log if x["action"] != "crown_kept_no_lidar_evidence")
    for o in S1["objects"]:
        if o.get("f16_crown_cap") and any(x.get("id") == o["id"] for x in log):
            o["sv_crown360"] = CODE_VERSION
    ch = sum(act.values())
    S1.setdefault("converted_from", {})
    if isinstance(S1["converted_from"], dict) and ch:
        S1["converted_from"]["sv_crown360"] = dict(version=CODE_VERSION, n=ch)
    return S1, dict(summary=dict(key=key, code=CODE_VERSION, changed=ch > 0, n_changed=ch, by_action=dict(act), **info,
                                 secs=round(time.time() - t0, 1)), log=log)

def detect(S, key):
    _, lg = fix(S, key)
    return [x for x in lg["log"] if x["action"] != "crown_kept_no_lidar_evidence"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default=""); ap.add_argument("--detect_only", action="store_true"); a = ap.parse_args()
    S = json.load(open(a.inp))
    S2, lg = fix(S, a.key)
    if a.detect_only:
        print(a.key, json.dumps(lg["summary"])); return
    json.dump(S2, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
    C.jdump(lg, os.path.splitext(a.out)[0] + "_crown360.json"); print(a.key, json.dumps(lg["summary"]))

if __name__ == "__main__":
    main()
