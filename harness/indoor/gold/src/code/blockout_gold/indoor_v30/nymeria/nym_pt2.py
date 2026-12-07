

import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nymlib import *
import pandas as pd
from scipy.spatial.transform import Rotation as Rot
A, B = sys.argv[1], sys.argv[2]
z = np.load(f"{WK}/raw/{B}/body/xdata.npz")
tx = z["timestamps_us"].astype(np.float64) * 1e-6; SP = z["segment_tXYZ"].reshape(len(tx), 23, 3).astype(np.float64)
SQ = z["segment_qWXYZ"].reshape(len(tx), 23, 4).astype(np.float64)
HEAD = 6
tb, Tb = load_traj(B); pb = Tb[:, :3, 3]

def speed(t, p, grid):
    q = np.stack([np.interp(grid, t, p[:, k]) for k in range(3)], 1)
    v = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) * 20.0
    return np.r_[v, v[-1]], q

gx = np.arange(tx[0], tx[-1], 0.05); vx, qx = speed(tx, SP[:, HEAD], gx)
ga = np.arange(tb[0], tb[-1], 0.05); va, qa = speed(tb, pb, ga)
a = (vx - vx.mean()) / vx.std(); b = (va - va.mean()) / va.std()
n = len(a) + len(b); F = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
lag = int(np.argmax(F)); lag = lag if lag < len(b) else lag - n
off0 = ga[0] + lag * 0.05 - gx[0]
corr = float(F.max() / len(a))
print("coarse offset", off0, "corr", round(corr, 3), flush=True)

def fit(off, rounds=3):
    sel = np.arange(0, len(tx), 24)
    t = tx[sel] + off; ok = (t > tb[0]) & (t < tb[-1]); sel = sel[ok]; t = t[ok]
    X = SP[sel, HEAD]; Rh = Rot.from_quat(SQ[sel, HEAD][:, [1, 2, 3, 0]]).as_matrix()
    Y = np.stack([np.interp(t, tb, pb[:, k]) for k in range(3)], 1)
    lever = np.zeros(3)
    for _ in range(rounds):
        Xl = X + np.einsum("nij,j->ni", Rh, lever)
        mx, my = Xl.mean(0), Y.mean(0); H = (Xl - mx)[:, :2].T @ (Y - my)[:, :2]
        U, S_, Vt = np.linalg.svd(H); R2 = Vt.T @ U.T
        if np.linalg.det(R2) < 0:
            Vt[1] *= -1; R2 = Vt.T @ U.T
        R = np.eye(3); R[:2, :2] = R2; tr = my - R @ mx

        Am = np.einsum("ij,njk->nik", R, Rh).reshape(-1, 3); bm = (Y - X @ R.T - tr).reshape(-1)
        lever = np.linalg.lstsq(Am, bm, rcond=None)[0]
    res = np.linalg.norm(Y - (X + np.einsum("nij,j->ni", Rh, lever)) @ R.T - tr, axis=1)
    return R, tr, lever, float(np.median(res)), float(np.percentile(res, 90))

best = None
for d in np.arange(-1.0, 1.0001, 0.05):
    r = fit(off0 + d, 1)
    if best is None or r[3] < best[1][3]:
        best = (off0 + d, r)
o1 = best[0]
for d in np.arange(-0.05, 0.0501, 0.005):
    r = fit(o1 + d, 3)
    if r[3] < best[1][3]:
        best = (o1 + d, r)
off, (R, tr, lever, rmed, r90) = best
print("offset", off, "res median", rmed, "p90", r90, "lever", lever, flush=True)

def clock(s):
    df = pd.read_csv(f"{mps_dir(s)}/closed_loop_trajectory.csv", usecols=["tracking_timestamp_us", "utc_timestamp_ns"]); q = df.to_numpy(np.float64)[::200]
    return np.linalg.lstsq(np.stack([q[:, 0] * 1e-6, np.ones(len(q))], 1), q[:, 1] * 1e-9, rcond=None)[0]

ka, ba = clock(A); kb, bb = clock(B)
t_head = ((kb * (tx + off) + bb) - ba) / ka

Sw = SP @ R.T + tr

Rh_all = Rot.from_quat(SQ[:, HEAD][:, [1, 2, 3, 0]]).as_matrix()
Xh = (SP[:, HEAD] + np.einsum("nij,j->ni", Rh_all, lever)) @ R.T + tr
sel = np.arange(0, len(tx), 24); ts_ = tx[sel] + off; ok = (ts_ > tb[0]) & (ts_ < tb[-1]); sel = sel[ok]; ts_ = ts_[ok]
rr = np.stack([np.interp(ts_, tb, pb[:, k]) for k in range(3)], 1) - Xh[sel]
k = 40; ker = np.ones(k) / k
rs = np.stack([np.convolve(np.pad(rr[:, i], (k // 2, k - 1 - k // 2), mode="edge"), ker, mode="valid") for i in range(3)], 1)
corr_t = np.stack([np.interp(tx + off, ts_, rs[:, i]) for i in range(3)], 1)
Sw = Sw + corr_t[:, None, :]
hf = np.linalg.norm(rr - rs, axis=1); drift = np.linalg.norm(rs, axis=1)
print("after drift correction: head residual median", np.median(hf), "p90", np.percentile(hf, 90), "correction median", np.median(drift), "max", drift.max(), flush=True)
Rseg = Rot.from_quat(SQ.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(len(tx), 23, 3, 3); Rseg = np.einsum("ij,nsjk->nsik", R, Rseg)
J = np.zeros((len(tx), 24, 3))
M = {0: 0, 1: 19, 2: 15, 3: 2, 4: 20, 5: 16, 6: 3, 7: 21, 8: 17, 9: 4, 10: 22, 11: 18, 12: 5, 13: 11, 14: 7, 16: 12, 17: 8, 18: 13, 19: 9, 20: 14, 21: 10}
for j, s in M.items():
    J[:, j] = Sw[:, s]
J[:, 15] = Sw[:, 6] + Rseg[:, 6, :, 2] * 0.10
J[:, 22] = J[:, 20] + (J[:, 20] - J[:, 18]) * 0.35; J[:, 23] = J[:, 21] + (J[:, 21] - J[:, 19]) * 0.35
step = 8
np.savez_compressed(f"{WK}/raw/{A}/pt2_body.npz", t=t_head[::step], J=J[::step].astype(np.float32), fc=z["foot_contacts"][::step])
info = dict(drift_corr=dict(window_s=4.0, head_res_after_median_m=float(np.median(hf)), head_res_after_p90_m=float(np.percentile(hf, 90)),
                            correction_median_m=float(np.median(drift)), correction_max_m=float(drift.max())), head_seq=A, pt2_seq=B, offset_s=off, coarse_offset_s=off0, speed_corr=corr, res_head_m=dict(median=rmed, p90=r90), lever_m=lever.tolist(),
            yaw_deg=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), t_head_range=[float(t_head[0]), float(t_head[-1])],
            note="GROUND TRUTH XSens body of the second participant, mapped to SMPL-24 joint layout (segment origins; head centre / hand tips approximated)")
json.dump(info, open(f"{WK}/raw/{A}/pt2_align.json", "w"), indent=1)
print(json.dumps(info), flush=True)
