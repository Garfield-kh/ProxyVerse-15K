

import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nymlib import *
seq = sys.argv[1]
import pandas as pd

def clock(rec):
    d = mps_dir(seq, rec)
    df = pd.read_csv(f"{d}/closed_loop_trajectory.csv", usecols=["tracking_timestamp_us", "utc_timestamp_ns"])
    a = df.to_numpy(np.float64)[::200]
    tr = a[:, 0] * 1e-6; ut = a[:, 1] * 1e-9
    A = np.stack([tr, np.ones_like(tr)], 1); k, b = np.linalg.lstsq(A, ut, rcond=None)[0]
    res = ut - (k * tr + b)
    return k, b, float(np.median(np.abs(res))), float(np.percentile(np.abs(res), 99))

kh, bh, rh, rh99 = clock("recording_head"); ko, bo, ro, ro99 = clock("recording_observer")
to, To = load_traj(seq, "recording_observer")
ut = ko * to + bo; th = (ut - bh) / kh
Ph = load_points(seq); Po = load_points(seq, "recording_observer")
from scipy.spatial import cKDTree
rng = np.random.default_rng(0); sub = Po[rng.choice(len(Po), min(50000, len(Po)), replace=False)]
dnn, _ = cKDTree(Ph).query(sub)
chk = dict(seq=seq, head_clock=[kh, bh, rh, rh99], obs_clock=[ko, bo, ro, ro99], nn_obs_to_head_points_m=dict(median=float(np.median(dnn)), p90=float(np.percentile(dnn, 90))),
           same_world=bool(np.median(dnn) < 0.05), n_obs=len(to))
json.dump(chk, open(f"{WK}/raw/{seq}/observer_check.json", "w"), indent=1)
if chk["same_world"]:
    np.savez_compressed(f"{WK}/raw/{seq}/observer_head.npz", t=th, p=To[:, :3, 3], R=To[:, :3, :3])
print(json.dumps(chk), flush=True)
