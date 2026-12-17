"""Marking color from photos (generic rule when map/city prior and photos conflict).
For each GT marking: sample every 0.5 m, project into every 4th frame (within 3-20 m), compare the color difference (R-B) of "paint pixels on the line" and "asphalt 0.6 m on both sides".
Rule: clear color evidence in the photos (>= 3 frame votes, >= 70% agreement) wins; otherwise the map (Waymo type) or the city prior (nuScenes road_divider).
No voting at night (asphalt too dark)."""
import os, numpy as np, cv2, warnings
_ALIAS, _ALIAS_TO = os.environ.get('PV_PATH_ALIAS', ''), os.environ.get('PV_PATH_ALIAS_TO', '')   # optional path alias rewrite (unset = none)
warnings.filterwarnings('ignore', category=RuntimeWarning)
YEL_RB, YEL_GB, WHT_RB = 30, 20, 12
MINFR, MINPX, YFRAC, WFRAC = 3, 40, 0.6, 0.15


def _img(sc, fi, cache):
    if fi not in cache:
        p = sc['frames'][fi]['image']; p2 = p.replace(_ALIAS + '/', _ALIAS_TO + '/') if _ALIAS else p
        cache[fi] = cv2.imread(p2 if os.path.exists(p2) else p)
    return cache[fi]


def _sample(im, uv, W):
    s = im.shape[1] / W; u = (uv * s).astype(int)
    pts = np.concatenate([u + np.array([dx, dy]) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    pts[:, 0] = pts[:, 0].clip(0, im.shape[1] - 1); pts[:, 1] = pts[:, 1].clip(0, im.shape[0] - 1)
    return im[pts[:, 1], pts[:, 0]].astype(float)


def line_colors(sc, lines, zfun, step=4):
    """lines: [np.array Nx2] -> [dict(color='yellow'|'white'|None, ...)]
    Per frame: pixels on the line vs asphalt pixels 0.6 m on both sides. Take pixels on the line >= 12 brighter than the asphalt median (paint),
    color difference dc = paint (R-B) median - asphalt (R-B) median. dc >= 18 votes yellow, dc <= 6 votes white.
    A color is decided only with >= 3 votes and >= 70% for one side, otherwise None (use map/prior)."""
    from shapely.geometry import LineString
    W, H = sc['width'], sc['height']; cache = {}
    frames = []
    for fi in range(0, len(sc['frames']), step):
        f = sc['frames'][fi]; M = np.array(f['c2w'], float)
        frames.append((fi, M, np.linalg.inv(M), np.array(f['K'], float)))
    out = []
    for p in lines:
        ls = LineString(p); n = max(2, int(ls.length / 0.5))
        G = np.array([ls.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n)])
        d = np.gradient(G, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; nrm = np.c_[-d[:, 1], d[:, 0]]
        sets = [G, G + nrm * 0.6, G - nrm * 0.6]
        Z = [zfun(x) for x in sets]
        if (~np.isnan(Z[0])).sum() < 5: out.append(dict(color=None, why='nosupport')); continue
        vy = vw = 0; dcs = []
        for fi, M, Mi, K in frames:
            if np.min(np.linalg.norm(G - M[:2, 3], axis=1)) > 20: continue
            im = None; vals = []
            for X2, z in zip(sets, Z):
                X = np.c_[X2, z]; ok = ~np.isnan(z)
                Xc = (Mi[:3, :3] @ np.nan_to_num(X).T + Mi[:3, 3:4]).T
                g = ok & (Xc[:, 2] > 3) & (Xc[:, 2] < 20)
                uv = (K @ Xc.T).T; uv = uv[:, :2] / np.where(np.abs(uv[:, 2:3]) < 1e-6, 1e-6, uv[:, 2:3])
                g &= (uv[:, 0] >= 2) & (uv[:, 0] < W - 3) & (uv[:, 1] >= H * 0.3) & (uv[:, 1] < H - 3)
                if g.sum() < 4: vals = None; break
                if im is None:
                    im = _img(sc, fi, cache)
                    if im is None: vals = None; break
                vals.append(_sample(im, uv[g], W))
            if vals is None: continue
            L, A = vals[0], np.vstack(vals[1:])
            ga = A.mean(1); gl = L.mean(1); am = np.median(ga)
            if am < 25: continue                                   # not used at night
            paint = L[gl >= am + 12]
            if len(paint) < 6: continue
            dc = np.median(paint[:, 2] - paint[:, 0]) - np.median(A[:, 2] - A[:, 0]); dcs.append(round(float(dc), 1))
            if dc >= 18: vy += 1
            elif dc <= 6: vw += 1
        nv = vy + vw
        c = None
        if nv >= 3 and vy >= 0.7 * nv: c = 'yellow'
        elif nv >= 3 and vw >= 0.7 * nv: c = 'white'
        out.append(dict(color=c, vy=vy, vw=vw, dc=float(np.median(dcs)) if dcs else None))
    return out
