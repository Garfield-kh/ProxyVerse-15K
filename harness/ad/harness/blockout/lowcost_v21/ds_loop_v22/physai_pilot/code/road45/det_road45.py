"""det_road45 -- #45 detector: road edge jaggedness / snaking / drivable width vs LiDAR.
python det_road45.py SCENE KEY OUT.json
Dataset-agnostic part (any scene): reference = the scene's own camera path (frames c2w), Gaussian-smoothed (15 m);
road = union of category 'road' stuff polygons.  Along the reference (0.5 m), the lateral run of road containing the
path gives the left/right edge offsets e(s) inside the camera-path span (+40 m ahead).  Per 10 m window:
  JAG    : RMS of e - median9m(e) > 0.25 m on either edge          (saw-tooth / chewed edges)
  SNAKE  : max |m - gauss15m(m)| > 0.6 m with |net change| < 1.0 m (m = median9m(e)) on either edge (wavy edge, not a width step)
physai only (road45/bev cache present): LiDAR drivable width W_L per window = median run width of the raw per-cell road-vote
majority (front-camera seg on LiDAR ground points, no smoothing); windows where LiDAR saw >= 60 % of the samples:
  NARROW : scene width < 0.75 W_L        WIDE : scene width > 1.35 W_L
count45 = number of windows with any flag.  Thresholds are judged against gold (gate: <= gold max), see road45/CALIB.md."""
import sys, os, json
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r45_common import smooth_ref, R45, CELL

STEP, DD, DMAX, WIN = 0.5, 0.25, 40.0, 10.0
ROUGH_T = float(os.environ.get('R45_ROUGH_T', 1.15))
JAG_T = float(os.environ.get('R45_JAG_T', 0.25)); SNAKE_T = float(os.environ.get('R45_SNAKE_T', 0.6))


def runs_along(inside, dd, d0_idx, gap=2):
    """for each row: contiguous True run containing (or nearest to, within 2 m) column d0_idx; gap tolerance `gap` cells."""
    n, m = inside.shape; L = np.full(n, np.nan); Rr = np.full(n, np.nan)
    for i in range(n):
        row = inside[i]
        if not row.any(): continue
        c = d0_idx
        if not row[c]:
            nz = np.where(row)[0]; k = nz[np.argmin(np.abs(nz - c))]
            if abs(k - c) * DD > 2.0: continue
            c = k
        a = c
        while True:
            k = next((k for k in range(1, gap + 2) if a - k >= 0 and row[a - k]), None)
            if k is None: break
            a -= k
        b = c
        while True:
            k = next((k for k in range(1, gap + 2) if b + k < m and row[b + k]), None)
            if k is None: break
            b += k
        Rr[i] = dd[a]; L[i] = dd[b]   # right edge = min d (right of path), left = max d
    return L, Rr


def main(scene, key, out):
    S = json.load(open(scene))
    cams = np.array([np.array(f["c2w"])[:3, 3] for f in S["frames"]])
    polys = [Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in S["objects"] if o.get("kind") == "stuff" and o.get("category") == "road" and len(o.get("poly") or []) >= 3]
    res = dict(key=key, scene=scene)
    if not polys:
        res.update(error="no road polygons", count45=None); json.dump(res, open(out, "w"), indent=1); print(json.dumps(res)); return
    U = unary_union(polys).buffer(0.05).buffer(-0.05)   # close mm gaps between tiles
    ref = smooth_ref(cams[:, :2], step=STEP, sigma_m=15.0, extend_m=40.0)
    # keep only the path span (+40 m ahead, nothing behind the first pose)
    sel = (ref["s"] >= 0); ref = {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(sel) else v) for k, v in ref.items()}
    dd = np.arange(-DMAX, DMAX + 1e-6, DD); P = ref["xy"][:, None, :] + dd[None, :, None] * ref["nrm"][:, None, :]
    inside = shapely.contains_xy(U, P[..., 0].ravel(), P[..., 1].ravel()).reshape(P.shape[:2])
    d0 = int(DMAX / DD)
    L, Rr = runs_along(inside, dd, d0)
    W = L - Rr
    n = len(L); wl = int(WIN / STEP); nw = n // wl
    m9 = lambda e: median_filter(np.nan_to_num(e, nan=np.nanmedian(e) if np.isfinite(e).any() else 0), size=int(9 / STEP), mode="nearest")
    flags = []; jag = snake = 0
    edges = {}
    for nm, e in (("left", L), ("right", Rr)):
        ok = np.isfinite(e)
        if ok.sum() < wl: edges[nm] = None; continue
        ei = np.interp(np.arange(n), np.where(ok)[0], e[ok]); m = m9(ei); hf = ei - m; lf = m - gaussian_filter1d(m, 15 / STEP, mode="nearest")
        edges[nm] = (ok, hf, lf, m)
    # LiDAR width (physai)
    WL = None; bev = f"{R45}/bev/{key}.npz"
    if os.path.exists(bev) and key.startswith("physai_"):
        b = np.load(bev); lo = b["lo"]; rv = b["road_v"]; ov = b["oth_v"]; tot = rv + ov
        maj = (rv > 0) & (rv >= ov)
        # seg reliability: share of road votes on the ground cells under the ego path (the path is drivable by definition)
        ego = b["ego"][:, :2]; ei = np.clip(((ego - lo) / CELL).astype(int), 0, np.array(rv.shape) - 1)
        rsh = rv[ei[:, 0], ei[:, 1]].sum() / max(tot[ei[:, 0], ei[:, 1]].sum(), 1); res["seg_path_road_share"] = round(float(rsh), 3)
        ii = np.clip(((P[..., 0] - lo[0]) / CELL).astype(int), 0, rv.shape[0] - 1); jj = np.clip(((P[..., 1] - lo[1]) / CELL).astype(int), 0, rv.shape[1] - 1)
        obs = tot[ii, jj] > 0; lm = maj[ii, jj]
        LL, RL = runs_along(lm, dd, d0, gap=4)   # 1 m gap tolerance for unobserved cells
        WL = LL - RL
        if rsh < 0.8: WL = None; res['width_check'] = 'not evaluated: camera segmentation labels < 80% of the ego-path ground as road (unreliable width reference)'
    from shapely.geometry import Polygon as _Pg
    CW = 30.0
    def wpoly(sl):
        a = ref["xy"][sl] + CW * ref["nrm"][sl]; b_ = ref["xy"][sl] - CW * ref["nrm"][sl]
        return _Pg(np.r_[a, b_[::-1]]).buffer(0)
    Usm = U.buffer(1.0).buffer(-2.0).buffer(1.0)
    okc = np.isfinite(L) & np.isfinite(Rr)
    if okc.sum() >= wl:
        cc = np.interp(np.arange(n), np.where(okc)[0], ((L + Rr) / 2)[okc]); cm = m9(cc); cres = cm - gaussian_filter1d(cm, 30 / STEP, mode="nearest")
        Wi = np.interp(np.arange(n), np.where(okc)[0], W[okc])
    else:
        cres = None
    win = []
    for k in range(nw):
        sl = slice(k * wl, (k + 1) * wl); f = dict(w=k, s0=float(ref["s"][sl][0]))
        wp = wpoly(slice(k * wl, min((k + 1) * wl + 1, n)))
        cut = wp.boundary.buffer(0.15)
        lb = U.intersection(wp).boundary.difference(cut).length; ls = Usm.intersection(wp).boundary.difference(cut).length
        f["rough"] = round(float(lb / ls), 3) if ls > 1.0 else None
        f["width"] = float(np.nanmedian(W[sl])) if np.isfinite(W[sl]).any() else None
        jj_ = []; ss_ = []
        for nm in ("left", "right"):
            if edges.get(nm) is None: continue
            ok, hf, lf, m = edges[nm]
            if ok[sl].mean() < 0.5: continue
            jj_.append(float(np.sqrt(np.mean(hf[sl][ok[sl]] ** 2))))
            ss_.append(float(np.max(np.abs(lf[sl]))) if abs(m[sl][-1] - m[sl][0]) < 1.0 else 0.0)
        f["jag_rms"] = max(jj_) if jj_ else None; f["snake_amp"] = max(ss_) if ss_ else None
        f["JAG"] = bool(jj_ and max(jj_) > JAG_T)
        if cres is not None and okc[sl].mean() >= 0.5:
            f["center_osc"] = float(np.max(np.abs(cres[sl]))); f["dW"] = float(np.ptp(m9(Wi)[sl]))
            f["SNAKE"] = bool(f["center_osc"] > SNAKE_T and f["dW"] < 1.5)
        else:
            f["SNAKE"] = False
        if WL is not None:
            okL = np.isfinite(WL[sl])
            if okL.mean() >= 0.6 and f["width"] is not None:
                f["width_lidar"] = float(np.nanmedian(WL[sl])); r = f["width"] / max(f["width_lidar"], 0.1); f["ratio"] = round(r, 3)
                f["NARROW"] = r < 0.75; f["WIDE"] = r > 1.35
        f["any"] = bool(f["JAG"] or f["SNAKE"] or f.get("NARROW") or f.get("WIDE"))
        win.append(f)
    cnt = lambda k: int(sum(1 for f in win if f.get(k)))
    ratios = [f["ratio"] for f in win if "ratio" in f]
    res.update(n_win=len(win), JAG=cnt("JAG"), SNAKE=cnt("SNAKE"), NARROW=cnt("NARROW") if WL is not None else None, WIDE=cnt("WIDE") if WL is not None else None,
               count45=cnt("any"), width_med=float(np.nanmedian(W)) if np.isfinite(W).any() else None,
               width_lidar_med=float(np.nanmedian(WL)) if WL is not None and np.isfinite(WL).any() else None,
               ratio_med=float(np.median(ratios)) if ratios else None, road_m2=float(U.area),
               perim_ratio=float(U.length / max(U.buffer(1.0).buffer(-1.0).length, 1e-6)), windows=win)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "windows"}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
