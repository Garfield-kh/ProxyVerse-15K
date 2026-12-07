
import numpy as np

HZ = 10.0
PITCH_AMP = 15.0
H_AMP = 0.30

def resample(L, fps_assume=None):
    ts = np.asarray(L["ts"], float)
    if fps_assume: ts = ts / fps_assume
    o = np.argsort(ts); ts = ts[o]; C = L["C"][o]; R = L["R"][o]
    keep = np.r_[True, np.diff(ts) > 1e-6]; ts, C, R = ts[keep], C[keep], R[keep]
    up = L["up"] / np.linalg.norm(L["up"])
    F = R[:, :, 2]
    t = np.arange(ts[0], ts[-1], 1 / HZ)
    Ci = np.stack([np.interp(t, ts, C[:, k]) for k in range(3)], 1)
    Fi = np.stack([np.interp(t, ts, F[:, k]) for k in range(3)], 1); Fi /= np.linalg.norm(Fi, axis=1, keepdims=True)
    gap = np.interp(t, ts[1:], np.diff(ts)) if len(ts) > 1 else np.zeros_like(t)
    pitch = np.degrees(np.arcsin(np.clip(Fi @ up, -1, 1)))
    h = Ci @ up

    a = np.array([1., 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1., 0])
    e1 = a - up * (a @ up); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
    yaw = np.unwrap(np.arctan2(Fi @ e2, Fi @ e1))
    xy = np.stack([Ci @ e1, Ci @ e2], 1)
    native_fps = (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)
    return dict(t=t - t[0], C=Ci, pitch=pitch, h=h, yaw=yaw, xy=xy, gap=gap, native_fps=native_fps, t0=ts[0])

def smooth(x, k):
    if k <= 1 or len(x) < k: return x
    pad = k // 2
    xp = np.pad(x, (pad, k - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")

def swings(x, amp):

    if len(x) < 2: return 0
    n = 0; ext = x[0]; d = 0; ref = x[0]
    lo = hi = x[0]
    for v in x:
        if d == 0:
            lo = min(lo, v); hi = max(hi, v)
            if hi - lo >= amp:
                d = 1 if v == hi else -1; ext = v; n += 1
        elif d == 1:
            if v > ext: ext = v
            elif ext - v >= amp: d = -1; ext = v; n += 1
        else:
            if v < ext: ext = v
            elif v - ext >= amp: d = 1; ext = v; n += 1
    return n

def win_metrics(S, a, b):
    sel = (S["t"] >= a) & (S["t"] < b)
    if sel.sum() < 20: return None
    t = S["t"][sel]; dur = t[-1] - t[0] + 1 / HZ
    p = smooth(S["pitch"][sel], 3); h = smooth(S["h"][sel], 5); yaw = smooth(S["yaw"][sel], 3)
    C = S["C"][sel]; Cs = np.stack([smooth(C[:, k], 10) for k in range(3)], 1)
    step = np.linalg.norm(np.diff(Cs, axis=0), axis=1); L = step.sum()
    w = int(5 * HZ); r = []; stat = 0; nw = 0
    for i in range(0, max(len(Cs) - w, 0), w // 2):
        pl = step[i:i + w].sum(); nw += 1
        if pl > 0.3: r.append(np.linalg.norm(Cs[i + w] - Cs[i]) / pl)
        else: stat += 1
    mins = dur / 60
    prate = np.abs(np.diff(p)) * HZ
    return dict(dur_s=round(dur, 1),
                pitch_mean=round(float(np.mean(p)), 1), pitch_std=round(float(np.std(p)), 1),
                pitch_p5=round(float(np.percentile(p, 5)), 1), pitch_p95=round(float(np.percentile(p, 95)), 1),
                pitch_rt_per_min=round(swings(p, PITCH_AMP) / 2 / mins, 2),
                pitch_rate_p90=round(float(np.percentile(prate, 90)), 1) if len(prate) else 0,
                down_frac=round(float(np.mean(p < -35)), 3), up_frac=round(float(np.mean(p > 30)), 3),
                h_std=round(float(np.std(h)), 3), h_range=round(float(np.ptp(h)), 2),
                h_rt_per_min=round(swings(h, H_AMP) / 2 / mins, 2),
                speed=round(L / dur, 3), path_m=round(L, 1),
                straight5=round(float(np.median(r)), 3) if r else np.nan,
                stationary_frac=round(stat / max(nw, 1), 3),
                yaw_rate=round(float(np.mean(np.abs(np.diff(yaw))) * HZ * 180 / np.pi), 1),
                yaw_turns=round(float(np.ptp(yaw) / (2 * np.pi)), 2),
                max_gap_s=round(float(S["gap"][sel].max()), 2))

def seq_metrics(S, win=30.0, step=10.0):
    full = win_metrics(S, 0, S["t"][-1] + 1)
    wins = []
    T = S["t"][-1]
    starts = np.arange(0, max(T - win, 0) + 1e-6, step) if T >= win else [0.0]
    for a in starts:
        m = win_metrics(S, a, a + win)
        if m: wins.append(dict(t0_s=round(float(a), 1), **m))
    return full, wins
