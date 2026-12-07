

import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nymlib import WK, P
sys.path.insert(0, f"{P}/data/indoor_v30/traj_screen/code")
import metrics as M, feat as FE
key = sys.argv[1]; E = json.load(open(sys.argv[2])); S = f"{WK}/segs/{key}"; OUT = f"{P}/data/indoor_v30/gold"
cm = json.load(open(f"{S}/cameras.json")); seg = json.load(open(f"{S}/seg.json"))
C = np.array([f["c2w"] for f in cm["frames"]], float); ts = np.array([f["t_device_s"] for f in cm["frames"]], float); ts = ts - ts[0]
L = dict(ts=ts, C=C[:, :3, 3], R=C[:, :3, :3], up=np.array([0, 0, 1.0]))
Sx = M.resample(L); res = []
for w0 in np.arange(0, max(Sx["t"][-1] - 30, 0) + 1e-6, 10.0):
    f = FE.osc_feats(Sx["t"], Sx["pitch"], Sx["h"], w0, w0 + 30)
    if f:
        res.append(dict(t0=float(w0), rt25=round(float(f["pitch_rt25_per_min"]), 2), hp_std=round(float(f["pitch_hp_std"]), 2),
                        scan=bool(f["pitch_rt25_per_min"] >= 5 and f["pitch_hp_std"] >= 9)))
nh = sum(r["scan"] for r in res); pm = M.win_metrics(Sx, 0, Sx["t"][-1] + 1)
sc = dict(rule="traj_screen (P/data/indoor_v30/traj_screen/code metrics.resample + feat.osc_feats) on the segment's GT MPS cameras: 30 s windows step 10 s; "
               "scan window = pitch_rt25_per_min >= 5 AND pitch_hp_std >= 9 deg; clip is scan if > half of the windows hit",
          window_video_s=[seg["window_start_video_s"], seg["window_start_video_s"] + seg["dur_s"]], n_win=len(res), n_scan_win=nh,
          scan_frac=round(nh / max(len(res), 1), 3), is_scan=bool(nh > len(res) / 2),
          max_rt25=max(r["rt25"] for r in res), max_hp_std=max(r["hp_std"] for r in res), wins=res,
          pitch_mean=round(float(pm["pitch_mean"]), 2), path_m=round(float(pm["path_m"]), 2), stationary_frac=round(float(pm["stationary_frac"]), 3))
hum = json.load(open(f"{S}/humans.json"))["humans"] if os.path.exists(f"{S}/humans.json") else []
ent = {"scene": f"{OUT}/starts/{key}/init_scene.json",
       "ver": "indoor_v30 nymeria mesh auto (MPS GT cameras, MoGe-2 x MPS semidense scale TSDF mesh structure + SAM3 objects to templates, "
              "fragments removed, PromptHMR people with observer MPS head GT), conv_auto.py + nym_start.py",
       "smpl": bool(E.get("smpl", len(hum) > 0)), "dataset": "Nymeria", "note": E["note"], "select_reason": E["select_reason"],
       "gt_used": E["gt_used"], "dur_s": seg["dur_s"], "n_frames": seg["n_frames"], "scan_check": sc,
       "window": dict(seq=seg["seq"], location=seg["location"], script=seg["script"], start_video_s=seg["window_start_video_s"], dur_s=seg["dur_s"],
                      path_m=seg.get("path_m")),
       "humans": [dict(id=h["id"], n_frames=len(h["boxes"]), frames=[h["boxes"][0]["frame"], h["boxes"][-1]["frame"]], provenance=h["provenance"]) for h in hum],
       "written": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(ent, open(f"{OUT}/starts/{key}/start_entry.json", "w"), indent=1)
print(key, "scan", nh, "/", len(res), sc["is_scan"], "max_rt25", sc["max_rt25"], "max_hp", sc["max_hp_std"], "humans", len(hum))
if "--ready" in sys.argv:
    t = time.strftime("%m-%d %H:%M", time.gmtime(time.time() + 8 * 3600))
    open(f"{OUT}/_status/READY_{key}", "w").write(f"{t} SGT {key}\n"); print("READY written", t)
