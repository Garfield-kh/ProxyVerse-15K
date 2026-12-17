"""road_reg2 = road_reg + curb parallelization (the lines on both sides of the road were still wiggly).
road_reg uses only a 15 m along-road median: small jitter is removed, but 20-40 m-scale wavy curbs remain (gold curbs are two parallel straight/gently curved lines).
On the road_reg result, in the reference-line (s, d) grid:
  1. For each row, take the continuous road segment [R(s), L(s)] containing the trajectory (or within 2 m of it) (allow 2 m gaps; do not break on small gaps between lanes);
  2. Apply a median EDGE_MED to each side's curb offset along s (keep real widening/narrowing steps), then Gaussian EDGE_SIG (remove waviness);
  3. Per row, move the curb to the smoothed line only when the curb deviates <= CMAX(2 m) (remove peaks, fill troughs); larger deviations are intersections/real widening and stay unchanged.
     Modify in the (s, d) grid, then map back to world coordinates using the same outline mapping as road_reg; outside the band (|d| > D_MAX) keep unchanged.
EDGE_MED / EDGE_SIG are checked on gold with --calib: gold road IoU should be >= 0.95 (the rule does not modify gold)."""
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import contains_xy
import road_reg as RR
EDGE_MED, EDGE_SIG, GAP, CMAX = 41.0, 8.0, 2.0, 2.0


def _runs(I, dd, d0):
    n = I.shape[0]; L = np.full(n, np.nan); R = np.full(n, np.nan); g = int(GAP / RR.DD)
    for i in range(n):
        row = I[i]
        if not row.any(): continue
        c = d0
        if not row[c]:
            nz = np.where(row)[0]; k = nz[np.argmin(np.abs(nz - c))]
            if abs(k - c) * RR.DD > 2.0: continue
            c = k
        a = c
        while True:
            k = next((k for k in range(1, g + 2) if a - k >= 0 and row[a - k]), None)
            if k is None: break
            a -= k
        b = c
        while True:
            k = next((k for k in range(1, g + 2) if b + k < len(row) and row[b + k]), None)
            if k is None: break
            b += k
        R[i] = dd[a]; L[i] = dd[b]
    return L, R


def _smooth(e, step):
    ok = np.isfinite(e)
    if ok.sum() < 3: return e, ok
    ei = np.interp(np.arange(len(e)), np.where(ok)[0], e[ok])
    m = median_filter(ei, size=int(EDGE_MED / step) | 1, mode="nearest")
    return gaussian_filter1d(m, EDGE_SIG / step, mode="nearest"), ok


def _to_poly(I, xy, nrm, dd):
    import cv2
    cs, _ = cv2.findContours(I.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); polys = []
    for c in cs:
        c = c[:, 0, :]
        if len(c) < 4: continue
        r = np.clip(c[:, 1], 0, len(xy) - 1); d = dd[np.clip(c[:, 0], 0, len(dd) - 1)]
        g = Polygon(xy[r] + d[:, None] * nrm[r]).buffer(0)
        if not g.is_empty and g.area > 1.0: polys.append(g)
    return unary_union(polys).simplify(0.3).buffer(0) if polys else None


def regularize(R0, ref, close_s=20.0, med_s=15.0):
    R, info = RR.regularize(R0, ref, close_s, med_s)
    if R is None or R.is_empty: return R, info
    xy, nrm = ref["xy"], ref["nrm"]; dd = np.arange(-RR.D_MAX, RR.D_MAX + 1e-6, RR.DD)
    step = float(np.median(np.linalg.norm(np.diff(xy, axis=0), axis=1))) if len(xy) > 1 else RR.DS
    P = xy[:, None, :] + dd[None, :, None] * nrm[:, None, :]
    I0 = contains_xy(R, P[..., 0], P[..., 1]); d0 = int(RR.D_MAX / RR.DD)
    L, Rr = _runs(I0, dd, d0)
    Ls, okL = _smooth(L, step); Rs, okR = _smooth(Rr, step)
    I = I0.copy(); nfill = nclear = 0
    # per row, move each path-run edge to the smoothed edge only when the deviation is a wave (<= CMAX); larger deviations are
    # junction mouths / real widenings and stay
    for i in range(len(L)):
        for e, es, side in ((L[i], Ls[i], 1), (Rr[i], Rs[i], -1)):
            if not np.isfinite(e) or abs(e - es) > CMAX: continue
            j_e = int(round((e + RR.D_MAX) / RR.DD)); j_s = int(round((es + RR.D_MAX) / RR.DD))
            if side * (j_s - j_e) > 0:      # smoothed edge further out -> fill the trough
                a, b = sorted((j_e, j_s)); nfill += int((~I[i, a:b + 1]).sum()); I[i, a:b + 1] = True
            elif j_s != j_e:                # smoothed edge further in -> clear the crest
                a, b = (j_s + 1, j_e) if side > 0 else (j_e, j_s - 1); nclear += int(I[i, a:b + 1].sum()); I[i, a:b + 1] = False
    reg = _to_poly(I, xy, nrm, dd)
    if reg is None: info["edge"] = "skipped: empty grid"; return R, info
    band = Polygon(np.r_[xy + RR.D_MAX * nrm, (xy - RR.D_MAX * nrm)[::-1]]).buffer(0)
    out = unary_union([reg.intersection(band), R.difference(band)]).buffer(0)
    ok = okL & okR
    wig = lambda e, es: float(np.nanpercentile(np.abs(e - es), 90)) if np.isfinite(e).any() else -1.0
    L2, R2 = _runs(I, dd, d0)
    info["edge"] = dict(wiggle_p90_left=wig(L, Ls), wiggle_p90_right=wig(Rr, Rs), after_left=wig(L2, Ls), after_right=wig(R2, Rs),
                        cells_fill=nfill, cells_clear=nclear, m2_reg=round(R.area, 1), m2_out=round(out.area, 1),
                        iou_vs_input=round(R0.intersection(out).area / max(R0.union(out).area, 1e-6), 3))
    return out, info
