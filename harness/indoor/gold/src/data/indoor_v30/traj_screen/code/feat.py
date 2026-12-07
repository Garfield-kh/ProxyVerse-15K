
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
import metrics as M
HZ = 10

def hp(p, win_s=8):
    return p - median_filter(p, size=int(win_s * HZ), mode="nearest")

def osc_feats(t, pitch, h, a, b):
    sel = (t >= a) & (t < b)
    if sel.sum() < 20: return None
    p = M.smooth(pitch[sel], 3); hh = M.smooth(h[sel], 5)
    mins = (sel.sum() / HZ) / 60
    q = hp(p)

    x = q - q.mean(); ac = np.correlate(x, x, "full")[len(x) - 1:]; ac = ac / max(ac[0], 1e-9)
    lo, hi = int(1.5 * HZ), min(int(12 * HZ), len(ac) - 1)
    per = float(ac[lo:hi].max()) if hi > lo else 0.0
    return dict(pitch_hp_std=round(float(np.std(q)), 2),
                pitch_rt25_per_min=round(M.swings(p, 25) / 2 / mins, 2),
                pitch_periodicity=round(per, 3),
                h_hp_std=round(float(np.std(hh - median_filter(hh, size=int(8 * HZ), mode="nearest"))), 3))
