

import sys, os, json, time, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nymlib import *
seq, key, tv0 = sys.argv[1], sys.argv[2], float(sys.argv[3]); DUR = float(sys.argv[4]) if len(sys.argv) > 4 else 62.0
FPS = 5.0; W, H = 640, 480
t0 = time.time(); out = f"{WK}/segs/{key}"; os.makedirs(f"{out}/frames", exist_ok=True)
al = json.load(open(f"{WK}/raw/{seq}/align.json")); rot = al["rot"]; dt = al["dt"]
tt, TT = load_traj(seq); ct, cp, cT = load_calib(seq)
nfr = int(round(DUR * FPS))
vidx = [int(round((tv0 + k / FPS) / dt)) for k in range(nfr)]
cap = cv2.VideoCapture(video_path(seq)); cap.set(cv2.CAP_PROP_POS_FRAMES, vidx[0]); cur = vidx[0]
frames = []; maps = None; mp_t = None
for k, vi in enumerate(vidx):
    while cur < vi:
        cap.grab(); cur += 1
    ok, im = cap.read(); cur += 1
    if not ok:
        print("read fail at", vi); break
    td = al["base"] + al["off"] + vi * dt
    p, Tdc = calib_at(ct, cp, cT, td); pp = scaled_params(p)
    if maps is None or abs(td - mp_t) > 5.0:
        mx, my, K = pinhole_maps(pp, rot, W, H, 90.0); maps = (mx, my); mp_t = td
    und = cv2.remap(im, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    cv2.imwrite(f"{out}/frames/{k:05d}.jpg", und, [cv2.IMWRITE_JPEG_QUALITY, 93])
    Twd = pose_at(tt, TT, td)[0]; c2w = cam_c2w(Twd, Tdc, rot)
    frames.append(dict(K=K, c2w=c2w.tolist(), t=round(k / FPS, 3), src_index=vi, t_device_s=round(td, 6), src_video_s=round(vi * dt, 4)))
cams = dict(width=W, height=H, frames=frames, outdoor=False)
json.dump(cams, open(f"{out}/cameras.json", "w"), indent=1)
pos = np.array([f["c2w"] for f in frames])[:, :3, 3]
lo = pos.min(0) - [6, 6, 0]; hi = pos.max(0) + [6, 6, 0]; zc = float(np.median(pos[:, 2])); lo[2] = zc - 3; hi[2] = zc + 3
Pw = load_points(seq); m = np.all((Pw >= lo) & (Pw <= hi), 1); Pc = Pw[m]
np.savez_compressed(f"{out}/points_sd.npz", P=Pc.astype(np.float32))
md = meta(seq)
path = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
seg = dict(sid=key, ds="nymeria", seq=seq, location=md["location"], script=md["script"], window_start_video_s=tv0, dur_s=DUR,
           n_frames=len(frames), src_fps=1 / dt, out_fps=FPS, W=W, H=H, rot=rot, align=dict(base=al["base"], off=al["off"], score=al["score"]),
           path_m=round(path, 2), crop_lo=lo.tolist(), crop_hi=hi.tolist(), n_semidense=int(m.sum()), pinhole="upright 90 deg (horizontal) pinhole 640x480, fx=fy=320",
           wall_s=round(time.time() - t0, 1))
json.dump(seg, open(f"{out}/seg.json", "w"), indent=1)
print(key, "frames", len(frames), "path", round(path, 1), "semidense", int(m.sum()), round(time.time() - t0, 1), "s", flush=True)
