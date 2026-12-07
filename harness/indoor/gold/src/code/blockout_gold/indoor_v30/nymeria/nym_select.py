

import sys, json, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
from nymlib import *
sys.path.insert(0, f"{P}/data/indoor_v30/traj_screen/code")
import metrics as M, feat as FE
seq = sys.argv[1]; DUR = float(sys.argv[2]) if len(sys.argv) > 2 else 62.0
al = json.load(open(f"{WK}/raw/{seq}/align.json")); rot = al["rot"]
tt, TT = load_traj(seq); ct, cp, cT = load_calib(seq)
Tdc = cT[len(cT) // 2]
vid_t0 = al["base"] + al["off"]; vid_dur = al["n_frames"] * al["dt"]
ts = np.arange(max(tt[0], vid_t0) + 1, min(tt[-1], vid_t0 + vid_dur) - 1, 0.1)
Twd = pose_at(tt, TT, ts); C = np.einsum("nij,jk->nik", Twd, Tdc @ np.diag([1, 1, 1, 1.0]))
Mup = np.eye(4); Mup[:3, :3] = R_up2raw(rot); C = C @ Mup

def scan_check(a, b):
    sel = (ts >= a) & (ts < b)
    L = dict(ts=ts[sel], C=C[sel, :3, 3], R=C[sel, :3, :3], up=np.array([0, 0, 1.0]))
    S = M.resample(L); res = []
    for w0 in np.arange(0, max(S["t"][-1] - 30, 0) + 1e-6, 10.0):
        f = FE.osc_feats(S["t"], S["pitch"], S["h"], w0, w0 + 30)
        if f:
            hit = bool(f["pitch_rt25_per_min"] >= 5 and f["pitch_hp_std"] >= 9)
            res.append(dict(t0=float(w0), rt25=f["pitch_rt25_per_min"], hp_std=f["pitch_hp_std"], scan=hit))
    nhit = sum(r["scan"] for r in res)
    pm = M.win_metrics(S, 0, S["t"][-1] + 1)
    return dict(rule="traj_screen: rt25>=5/min & hp_std>=9 deg per 30 s window (step 10 s); scan if > half windows hit",
                windows=res, n_hit=nhit, n_win=len(res), is_scan=bool(nhit > len(res) / 2), pitch_mean=pm["pitch_mean"], speed=pm["speed"],
                path_m=pm["path_m"], stationary_frac=pm["stationary_frac"], yaw_rate=pm["yaw_rate"])

ang = np.degrees(np.linalg.norm(Rr.from_matrix(np.einsum("nji,njk->nik", C[:-1, :3, :3], C[1:, :3, :3])).as_rotvec(), axis=1)) * 10
out = []
for a in np.arange(ts[0], ts[-1] - DUR, 5.0):
    sel = (ts >= a) & (ts < a + DUR)
    p = C[sel, :3, 3]; path = float(np.linalg.norm(np.diff(p[::5], axis=0), axis=1).sum())
    ext = float(np.ptp(p[:, :2], axis=0).max())
    out.append(dict(t0_dev=float(a), t0_video_s=float(a - vid_t0), path_m=round(path, 1), extent_m=round(ext, 2),
                    rot_med=round(float(np.median(ang[sel[:-1]])), 1), rot_p90=round(float(np.percentile(ang[sel[:-1]], 90)), 1)))
for o in out:
    o["score"] = round(min(o["path_m"], 40) * 0.5 + min(o["extent_m"], 8) - o["rot_med"] * 0.4 - o["rot_p90"] * 0.05, 2)
out.sort(key=lambda o: -o["score"])
for o in out:
    o["scan_check"] = scan_check(o["t0_dev"], o["t0_dev"] + DUR)
json.dump(dict(seq=seq, dur=DUR, windows=out), open(f"{WK}/raw/{seq}/windows.json", "w"), indent=1)
for o in out[:12]:
    sc = o["scan_check"]
    print(round(o["t0_video_s"], 1), o["path_m"], o["extent_m"], o["rot_med"], o["rot_p90"], o["score"], "scan", sc["n_hit"], "/", sc["n_win"], sc["is_scan"], "pitch", sc["pitch_mean"])
