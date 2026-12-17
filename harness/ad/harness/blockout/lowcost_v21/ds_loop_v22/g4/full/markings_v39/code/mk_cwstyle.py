"""Crosswalk style classification (from photos, CPU): for each GT crosswalk polygon, project road points inside the polygon and near its two long edges into several frames and read brightness,
classify as zebra (striped crosswalk) / lines (only two parallel edge lines: common US crosswalks, dashed crossing lines at Singapore signalized junctions) / unknown (unclear, keep stripes).
Criteria (relative to nearby asphalt brightness): bright-pixel fraction of the inner band, inner; bright fraction of 0.3 m bands on the two long edges, edge.
  inner >= 0.15  -> zebra (large striped interior)
  inner <= 0.05 (<= 0.02 when the half width > 3.5 m) and the brightest row within +-1.2 m of each long edge has bright fraction >= 0.20 -> lines (two edge lines / dashed crossing lines)
  Only pixels within 3-15 m; asphalt brightness = 30th percentile of this frame's samples, bright = above min(asphalt+35, 245); too dark / overexposed frames (asphalt < 15 or > 200) skipped; inner points restricted to the polygon shrunk by 0.3 m.
  Otherwise / valid frames < 3 -> unknown (keep stripes, as in the old version)
Usage (library): classify(key, sc, polys) -> [dict(style, inner, edge, nfr)]"""
import json, os, math, warnings
_ALIAS, _ALIAS_TO = os.environ.get('PV_PATH_ALIAS', ''), os.environ.get('PV_PATH_ALIAS_TO', '')   # optional path alias rewrite (unset = none)
import shapely
warnings.filterwarnings('ignore', category=RuntimeWarning)
import numpy as np, cv2
from shapely.geometry import Polygon, Point
import shapely

ZEBRA_IN, LINES_IN = 0.15, 0.05
EB = 1.2            # search for edge lines within +-1.2 m of the long edges (map-to-photo alignment error about 0.5-1 m)
LINES_EDGE = 0.20   # the brightest row on each edge must reach this fraction to count as two real edge lines
DMAX = 15.0         # only pixels within 15 m (a 0.2 m line far away is less than 1 pixel wide in the image)


def _frame_img(sc, fi, cache):
    if fi not in cache:
        p = sc['frames'][fi]['image']; p = p.replace(_ALIAS + '/', _ALIAS_TO + '/') if _ALIAS else p
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE) if os.path.exists(p) else None
        if im is None:
            p2 = sc['frames'][fi]['image']; im = cv2.imread(p2, cv2.IMREAD_GRAYSCALE) if os.path.exists(p2) else None
        cache[fi] = im
    return cache[fi]


def classify(key, sc, polys, zfun, step=4):
    W, H = sc['width'], sc['height']; nf = len(sc['frames']); cache = {}
    frames = []
    for fi in range(0, nf, step):
        f = sc['frames'][fi]; M = np.array(f['c2w'], float); K = np.array(f['K'], float)
        frames.append((fi, M, np.linalg.inv(M), K))
    out = []
    for q in polys:
        r = q.minimum_rotated_rectangle; xy = np.array(r.exterior.coords)[:4]
        e1, e2 = xy[1] - xy[0], xy[2] - xy[1]
        lv = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        u = lv / np.linalg.norm(lv); v = np.array([-u[1], u[0]]); c = np.array(r.centroid.coords[0])
        P = np.array(q.exterior.coords); su = (P - c) @ u; sv = (P - c) @ v
        hw = (sv.max() - sv.min()) / 2; vc = (sv.max() + sv.min()) / 2
        U = np.arange(su.min() + 0.5, su.max() - 0.5, 0.1)
        if len(U) < 10 or hw < 0.9:
            out.append(dict(style='unknown', why='small')); continue
        # rows: inner (> 0.8 m from the edges), the two long edges +-0.6 m, outer asphalt reference
        rows_in = np.arange(-hw + 0.8, hw - 0.8 + 1e-6, 0.2) if hw > 1.0 else np.array([0.0])
        rows_e = np.r_[np.arange(-hw - EB, -hw + EB + 0.01, 0.1), np.arange(hw - EB, hw + EB + 0.01, 0.1)]
        rows_r = np.r_[np.arange(-hw - 2.6, -hw - 1.4, 0.3), np.arange(hw + 1.5, hw + 2.6, 0.3)]
        allr = np.r_[rows_in, rows_e, rows_r]; nin, ne = len(rows_in), len(rows_e)
        G = (c[None, None, :] + u[None, None, :] * U[None, :, None] + v[None, None, :] * (vc + allr)[:, None, None]).reshape(-1, 2)
        z = zfun(G)
        inside = shapely.contains_xy(q.buffer(-0.3), G[:, 0], G[:, 1]).reshape(len(allr), len(U))
        z = z.reshape(len(allr), len(U)); z[:nin][~inside[:nin]] = np.nan; z = z.reshape(-1)   # inner rows: only points inside the polygon
        X = np.c_[G, z]
        R = np.full((len(frames), len(allr), len(U)), np.nan); nfr = 0; rowfr = []
        for k, (fi, M, Mi, K) in enumerate(frames):
            cam = M[:3, 3]
            if q.distance(Point(cam[:2])) > 40: continue
            Xc = (Mi[:3, :3] @ X.T + Mi[:3, 3:4]).T
            good = (Xc[:, 2] > 3) & (Xc[:, 2] < DMAX) & ~np.isnan(Xc[:, 2])
            uv = (K @ np.nan_to_num(Xc).T).T; uv = uv[:, :2] / np.where(np.abs(uv[:, 2:3]) < 1e-6, 1e-6, uv[:, 2:3])
            good &= (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= H * 0.3) & (uv[:, 1] < H - 1)
            gg = good.reshape(len(allr), len(U))
            if gg[:nin].sum() < 20 or gg[nin:nin + ne].sum() < 20: continue
            im = _frame_img(sc, fi, cache)
            if im is None: continue
            s = im.shape[1] / W; uvp = uv * s
            val = im[uvp[:, 1].astype(int).clip(0, im.shape[0] - 1), uvp[:, 0].astype(int).clip(0, im.shape[1] - 1)].astype(float)
            val = np.where(good, val, np.nan).reshape(len(allr), len(U))
            rmed = np.nanpercentile(val, 30)                 # asphalt brightness: 30th percentile of all samples in this frame (outer reference rows may fall on bright sidewalk)
            if not (15 <= rmed <= 200): continue           # skip too dark / overexposed frames
            thr = min(rmed + 35, 245)
            R[k] = np.where(np.isnan(val), np.nan, (val > thr).astype(float)); nfr += 1
        if nfr < 3:
            out.append(dict(style='unknown', why='nfr', nfr=nfr)); continue
        with np.errstate(all='ignore'):
            RF = np.nanmean(R, axis=2)                       # [frame, row] bright fraction per frame per row
            RF = RF[~np.isnan(RF).all(1)]
            fin = float(np.nanmedian(np.nanmean(RF[:, :nin], axis=1)))
            h = ne // 2                                       # edge lines: per frame take the brightest row on that side (row index shifts with pose jitter), then the median over frames
            e1 = float(np.nan_to_num(np.nanmedian(np.nanmax(RF[:, nin:nin + h], axis=1))))
            e2 = float(np.nan_to_num(np.nanmedian(np.nanmax(RF[:, nin + h:nin + ne], axis=1))))
        if fin >= ZEBRA_IN: st = 'zebra'
        elif fin <= (LINES_IN if hw <= 3.5 else 0.02) and min(e1, e2) >= LINES_EDGE: st = 'lines'
        else: st = 'unknown'
        out.append(dict(style=st, inner=round(fin, 3), edge=[round(e1, 3), round(e2, 3)], nfr=nfr))
    return out
