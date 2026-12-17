"""Nymeria WEARER full-body GT (XSens body_motion of the head-recording participant) -> MPS world + head tracking time (local_p1 Nymeria GT
adapter).  Same person wears the Aria glasses and the XSens suit, so the body is locked to the GT camera:
  1. time: XSens Head-segment horizontal speed vs Aria device speed (20 Hz) -> FFT cross-correlation (coarse), then fine 5 ms grid on the
     head ORIENTATION residual (angular velocity magnitudes, which do not drift).  t_tracking = t_xsens + off  (same device clock family as
     nym_pt2.py; the head recording is the reference, so no utc hop).
  2. world (global, for reporting): Umeyama yaw+translation of XSens head (+ lever) -> device position, like nym_pt2.py -> residual before /
     after the 4 s drift correction.
  3. HEAD-LOCKED body (used): constant rigid T_off = XSens head segment -> Aria device (rotation chordal mean + translation mean over the
     whole recording in the globally aligned world); per frame body_world = T_world_device(t) @ inv(T_off) @ inv(T_xworld_head(t)) @ X_xworld.
     This removes XSens global position AND yaw drift; limb pose relative to the camera keeps only XSens' own body accuracy.
  python nym_wearer.py <seq>  -> OUT/_nymgt/<seq>/wearer_body.npz {t (head tracking s, 30 Hz), S (N,23,3) segment origins world,
                                 Q (N,23,4) segment rotations world xyzw}, wearer_align.json"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys, os, json, numpy as np
sys.path.insert(0, (V2B_PROJ + "/code/blockout_gold/indoor_v30/nymeria"))
from nymlib import load_traj, WK
from scipy.spatial.transform import Rotation as Rot
OUT = os.environ.get("DSH_OUT", (V2B_PROJ + "/data/indoor_v30/dsh_in/ws")) + "/_nymgt"
seq = sys.argv[1]; od = f"{OUT}/{seq}"; os.makedirs(od, exist_ok=True)
z = np.load(f"{WK}/raw/{seq}/body/xdata.npz")
tx = z["timestamps_us"].astype(np.float64) * 1e-6; n = len(tx)
SP = z["segment_tXYZ"].reshape(n, 23, 3).astype(np.float64); SQ = z["segment_qWXYZ"].reshape(n, 23, 4).astype(np.float64)
fps = int(z["frameRate"][0]); HEAD = 6
fi = z["frame_index"].astype(np.float64); fit = np.polyfit(fi[::50], tx[::50], 1); dev = np.abs(tx - np.polyval(fit, fi))
keep = dev < max(1.0, 5 * np.median(dev))                                  # glitch samples (rush act2: single samples 800-3000 s off)
keep &= np.r_[True, tx[1:] > np.maximum.accumulate(np.where(keep, tx, -1e18))[:-1]]   # repeated / backward timestamps
n_bad = int((~keep).sum()); tx, SP, SQ = tx[keep], SP[keep], SQ[keep]; n = len(tx)
ta, Ta = load_traj(seq); pa = Ta[:, :3, 3]
Rh = Rot.from_quat(SQ[:, HEAD][:, [1, 2, 3, 0]])


def speed(t, p, grid):
    q = np.stack([np.interp(grid, t, p[:, k]) for k in range(3)], 1)
    v = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) * 20.0
    return np.r_[v, v[-1]]


gx = np.arange(tx[0], tx[-1], 0.05); vx = speed(tx, SP[:, HEAD], gx)
ga = np.arange(ta[0], ta[-1], 0.05); va = speed(ta, pa, ga)
a = (vx - vx.mean()) / vx.std(); b = (va - va.mean()) / va.std()
N2 = len(a) + len(b); F = np.fft.irfft(np.fft.rfft(b, N2) * np.conj(np.fft.rfft(a, N2)), N2)
lag = int(np.argmax(F)); lag = lag if lag < len(b) else lag - N2
off0 = ga[0] + lag * 0.05 - gx[0]; corr = float(F.max() / len(a))
print(seq, "coarse offset", round(off0, 3), "corr", round(corr, 3), flush=True)

# fine: angular speed of the head segment vs the device (both rigid on the same head) at 20 Hz
from scipy.spatial.transform import Slerp
sla = Slerp(ta, Rot.from_matrix(Ta[:, :3, :3])); slx = Slerp(tx, Rh)


def angspeed(sl, t):
    R = sl(t); return np.linalg.norm((R[:-1].inv() * R[1:]).as_rotvec(), axis=1) / np.diff(t)


g = np.arange(max(ta[0], tx[0] + off0) + 3, min(ta[-1], tx[-1] + off0) - 3, 0.05)
wa = angspeed(sla, g)


def ores(off):
    tq = np.clip(g - off, tx[0], tx[-1]); return float(np.mean(np.abs(angspeed(slx, tq) - wa)))


cands = np.arange(off0 - 0.5, off0 + 0.5001, 0.02); r1 = [ores(o) for o in cands]; o1 = cands[int(np.argmin(r1))]
cands = np.arange(o1 - 0.03, o1 + 0.0301, 0.005); r2 = [ores(o) for o in cands]; off = float(cands[int(np.argmin(r2))])
print("fine offset", round(off, 3), "ang-speed residual rad/s", round(min(r2), 4), "at coarse", round(ores(off0), 4), flush=True)

# global yaw + translation (report only) at 10 Hz
sel = np.arange(0, n, max(1, fps // 10)); t = tx[sel] + off; ok = (t > ta[0]) & (t < ta[-1]); sel = sel[ok]; t = t[ok]
X = SP[sel, HEAD]; RX = Rh[sel].as_matrix(); Y = np.stack([np.interp(t, ta, pa[:, k]) for k in range(3)], 1)
lever = np.zeros(3)
for _ in range(3):
    Xl = X + np.einsum("nij,j->ni", RX, lever); mx, my = Xl.mean(0), Y.mean(0)
    U, S_, Vt = np.linalg.svd((Xl - mx)[:, :2].T @ (Y - my)[:, :2]); R2 = Vt.T @ U.T
    if np.linalg.det(R2) < 0: Vt[1] *= -1; R2 = Vt.T @ U.T
    R = np.eye(3); R[:2, :2] = R2; tr = my - R @ mx
    lever = np.linalg.lstsq(np.einsum("ij,njk->nik", R, RX).reshape(-1, 3), (Y - X @ R.T - tr).reshape(-1), rcond=None)[0]
res_g = np.linalg.norm(Y - (X + np.einsum("nij,j->ni", RX, lever)) @ R.T - tr, axis=1)

# head-locked: T_off = inv(T_wxh_aligned) @ T_wd  (constant)
Ta_s = np.tile(np.eye(4), (len(t), 1, 1)); Ta_s[:, :3, :3] = sla(t).as_matrix(); Ta_s[:, :3, 3] = Y
Txh = np.tile(np.eye(4), (len(t), 1, 1)); Txh[:, :3, :3] = R @ RX; Txh[:, :3, 3] = X @ R.T + tr
Toff = np.linalg.inv(Txh) @ Ta_s
Roff = Rot.from_matrix(Toff[:, :3, :3]); Rm = Roff.mean(); toff_med = np.median(Toff[:, :3, 3], 0)
# translation (device position in the XSens head frame) WITHOUT the XSens position drift: high-pass (4 s) both sides,
# hp(p_dev - p_xh) = hp(R_xh) @ t  -> least squares (the rigid-head rotation makes t observable; residual ~1-2 cm)
from scipy.ndimage import uniform_filter1d
hp = lambda x: x - uniform_filter1d(x, 40, axis=0, mode="nearest")          # 10 Hz samples -> 4 s
RXa = np.einsum("ij,njk->nik", R, RX); pxa = X @ R.T
Ahp = np.stack([hp(RXa[:, :, j]) for j in range(3)], 2); rhp = hp(Y - pxa)
toff = np.linalg.lstsq(Ahp.reshape(-1, 3), rhp.reshape(-1), rcond=None)[0]
lev_res = np.linalg.norm(rhp - np.einsum("nij,j->ni", Ahp, toff), axis=1)
ang_dev = np.degrees((Roff * Rm.inv()).magnitude())
T_off = np.eye(4); T_off[:3, :3] = Rm.as_matrix(); T_off[:3, 3] = toff
print("T_off rot spread deg median/p90", round(np.median(ang_dev), 2), round(np.percentile(ang_dev, 90), 2), "t", np.round(toff, 3), flush=True)

# output at 30 Hz over the overlap
step = fps // 30; idx = np.arange(0, n, step); th = tx[idx] + off; ok = (th > ta[0]) & (th < ta[-1]); idx = idx[ok]; th = th[ok]
Twd = np.tile(np.eye(4), (len(th), 1, 1)); Twd[:, :3, :3] = sla(th).as_matrix()
for k in range(3): Twd[:, k, 3] = np.interp(th, ta, pa[:, k])
Txw_h = np.tile(np.eye(4), (len(th), 1, 1)); Txw_h[:, :3, :3] = Rh[idx].as_matrix(); Txw_h[:, :3, 3] = SP[idx, HEAD]
M = Twd @ np.linalg.inv(T_off) @ np.linalg.inv(Txw_h)          # xsens-world -> MPS world, per frame (head locked)
S = np.einsum("nij,nsj->nsi", M[:, :3, :3], SP[idx]) + M[:, None, :3, 3]
Rs = Rot.from_quat(SQ[idx].reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(len(idx), 23, 3, 3)
Rs = np.einsum("nij,nsjk->nsik", M[:, :3, :3], Rs)
Q = Rot.from_matrix(Rs.reshape(-1, 3, 3)).as_quat().reshape(len(idx), 23, 4)
# sanity: feet height vs head (stature) and the head-locked vs global difference of the pelvis
Sg = (SP[idx] @ R.T + tr)
dpel = np.linalg.norm((S[:, 0] - Sg[:, 0])[:, :2], axis=1)
# position-locked alternative (nym_pt2.py style): global yaw+translation + 4 s low-frequency drift correction of the head (+lever) onto the device
Rh_all = Rh.as_matrix(); Xh = (SP[:, HEAD] + np.einsum("nij,j->ni", Rh_all, toff)) @ R.T + tr
rr = Y - Xh[sel]; kk = 40; ker = np.ones(kk) / kk
rs = np.stack([np.convolve(np.pad(rr[:, i], (kk // 2, kk - 1 - kk // 2), mode="edge"), ker, mode="valid") for i in range(3)], 1)
corr_t = np.stack([np.interp(th, t, rs[:, i]) for i in range(3)], 1)
Sp = SP[idx] @ R.T + tr + corr_t[:, None, :]
hres = np.linalg.norm(rr - rs, axis=1)
np.savez_compressed(f"{od}/wearer_body.npz", t=th, S=S.astype(np.float32), Q=Q.astype(np.float32), Sp=Sp.astype(np.float32), fc=z["foot_contacts"][keep][idx])
info = dict(seq=seq, n_bad_timestamps=n_bad, fps_xsens=fps, n_xsens=n, dur_s=float(tx[-1] - tx[0]), offset_s=off, coarse_offset_s=off0, speed_corr=corr,
            angspeed_res=min(r2), global_rigid_res_m=dict(median=float(np.median(res_g)), p90=float(np.percentile(res_g, 90))),
            lever_m=lever.tolist(), yaw_deg=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))),
            T_off=T_off.tolist(), T_off_t_median_old=toff_med.tolist(), poslock_head_res_m=dict(median=float(np.median(hres)), p90=float(np.percentile(hres, 90))), lever_hp_res_m=float(np.median(lev_res)), T_off_rot_spread_deg=dict(median=float(np.median(ang_dev)), p90=float(np.percentile(ang_dev, 90))),
            headlocked_vs_global_pelvis_xy_m=dict(median=float(np.median(dpel)), p90=float(np.percentile(dpel, 90))),
            t_range=[float(th[0]), float(th[-1])], out_hz=30,
            note="GROUND TRUTH XSens wearer body, head-locked to the Aria MPS device pose (T_off constant)")
json.dump(info, open(f"{od}/wearer_align.json", "w"), indent=1)
print(json.dumps({k: v for k, v in info.items() if k != "T_off"}), flush=True)
