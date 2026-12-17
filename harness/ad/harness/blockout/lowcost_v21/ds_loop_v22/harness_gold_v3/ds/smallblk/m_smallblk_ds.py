

import argparse, json, os, re, sys, ast
import numpy as np
from shapely.geometry import Polygon, MultiPoint, LineString
from shapely import contains_xy
from scipy.spatial import cKDTree
from scipy import ndimage
STG = (__import__("os").environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
CAT = re.compile(r'^(wall|building|facade.*|boundary wall|retaining wall)$', re.I)
STRUCT = re.compile(r'wall|building|facade', re.I)
THR = dict(n_min=20, inl=0.40, hcov=0.35, frac_bwf=0.50, dens_bwf=1.0)
BUF, ZPAD, PLANE_D, ZBIN = 0.3, 0.3, 0.15, 0.2

def L(x):
    if isinstance(x, (list, dict)): return x
    if not x: return []
    try: return json.loads(x)
    except Exception: return ast.literal_eval(x)

def box_corners(b):
    c = np.asarray(b['center'], float); s = np.abs(np.asarray(b['size'], float)) / 2; R = np.asarray(b.get('R', np.eye(3)), float)
    return np.array([c + R @ (np.array([dx, dy, dz]) * s) for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)])

def geom(o):

    try:
        if o.get('poly') and o.get('height') not in (None, ''):
            P = np.asarray(L(o['poly']), float); z0 = P[:, 2].min() if P.shape[1] > 2 else 0.0
            g = Polygon(P[:, :2]).buffer(max(float(o.get('thickness') or 0) / 2, 0.05)) if len(P) >= 3 else LineString(P[:, :2]).buffer(max(float(o.get('thickness') or 0) / 2, 0.05))
            return g, float(z0), float(z0) + float(o['height'])
        ps = [p for p in L(o.get('parts')) if isinstance(p, dict) and 'center' in p and 'size' in p]
        if not ps:
            ps = [b for b in L(o.get('boxes')) if isinstance(b, dict) and 'center' in b][:1]
        if not ps: return None
        A = np.vstack([box_corners(p) for p in ps])
        return MultiPoint([tuple(x) for x in A[:, :2]]).convex_hull, float(A[:, 2].min()), float(A[:, 2].max())
    except Exception:
        return None

class Pts:
    def __init__(self, key):
        d = np.load(f'{STG}/{key}/materials/points_static_sem.npz'); cls = [str(x) for x in d['seg_classes']]
        sem = d['sem']; X = d['xyz'].astype(np.float64)
        keep = sem != (cls.index('sky') if 'sky' in cls else -1)
        self.X, self.sem = X[keep], sem[keep]
        self.bw = np.isin(self.sem, [cls.index(c) for c in ('building', 'wall') if c in cls])
        self.bwf = np.isin(self.sem, [cls.index(c) for c in ('building', 'wall', 'fence') if c in cls])
        self.veg = np.isin(self.sem, [cls.index(c) for c in ('vegetation', 'terrain') if c in cls])
        gi = np.isin(self.sem, [cls.index(c) for c in ('road', 'sidewalk', 'terrain') if c in cls])
        self.cls = cls
        self.kd = cKDTree(self.X[:, :2])

        Xg = self.X[gi]; lo = self.X[:, :2].min(0) - 4; hi = self.X[:, :2].max(0) + 4; self.lo, self.c = lo, 2.0
        n = (np.ceil((hi - lo) / self.c)).astype(int) + 1; g = np.full(tuple(n), np.nan)
        if len(Xg):
            ij = ((Xg[:, :2] - lo) / self.c).astype(int)
            for (i, j), z in zip(*_p10(ij, Xg[:, 2])):
                g[i, j] = z
            m = np.isnan(g)
            if m.any() and (~m).any():
                _, (ii, jj) = ndimage.distance_transform_edt(m, return_indices=True); g = g[ii, jj]
        else:
            g[:] = 0.0
        self.G = g

    def gz(self, xy):
        ij = np.clip(((np.asarray(xy) - self.lo) / self.c).astype(int), 0, np.array(self.G.shape) - 1)
        return self.G[ij[..., 0], ij[..., 1]]

def _p10(ij, z):
    k = ij[:, 0].astype(np.int64) * 100000 + ij[:, 1]; o = np.lexsort((z, k)); k, z, ij = k[o], z[o], ij[o]
    u, st, cnt = np.unique(k, return_index=True, return_counts=True)
    sel = st + (0.1 * (cnt - 1)).astype(int)
    return [tuple(x) for x in ij[sel]], z[sel]

def features(P, g, z0, z1):
    c0 = g.buffer(BUF); x0, y0, x1, y1 = c0.bounds
    idx = np.asarray(P.kd.query_ball_point([(x0 + x1) / 2, (y0 + y1) / 2], np.hypot(x1 - x0, y1 - y0) / 2 + 0.1), int)
    gzc = float(P.gz(np.array([g.centroid.x, g.centroid.y])))
    zlo = max(z0, gzc + 0.3); zhi = z1 + ZPAD
    rr = g.minimum_rotated_rectangle; cc = np.asarray(rr.exterior.coords)[:4]
    e = [np.hypot(*(cc[(i + 1) % 4] - cc[i])) for i in range(4)]; Lm, Wm = max(e), min(e)
    f = dict(L=round(Lm, 2), W=round(Wm, 2), h=round(z1 - z0, 2), gz=round(gzc, 2), z0=round(z0, 2), z1=round(z1, 2))
    if len(idx):
        idx = idx[contains_xy(c0, P.X[idx, 0], P.X[idx, 1])]
        idx = idx[(P.X[idx, 2] >= zlo) & (P.X[idx, 2] <= zhi)]
    n = len(idx); nbw = int(P.bw[idx].sum()) if n else 0
    f.update(frac_bwf=round(float(P.bwf[idx].mean()), 3) if n else 0.0, frac_veg=round(float(P.veg[idx].mean()), 3) if n else 0.0)
    face = max(Lm * max(zhi - zlo, 0.3), 0.3); nbwf = int(P.bwf[idx].sum()) if n else 0
    f.update(n=n, nbw=nbw, frac_bw=round(nbw / n, 3) if n else 0.0, dens_bw=round(nbw / face, 2), dens_bwf=round(nbwf / face, 2))
    if n:
        u, cn = np.unique(P.sem[idx], return_counts=True); f['top_cls'] = {P.cls[a]: int(b) for a, b in sorted(zip(u, cn), key=lambda t: -t[1])[:3]}
    if n >= 5:
        Q = P.X[idx, :2]; m = Q.mean(0); _, _, vt = np.linalg.svd(Q - m, full_matrices=False); nrm = vt[1]
        d = np.abs((Q - m) @ nrm); inl = d < PLANE_D
        zb = np.arange(zlo, zhi + 1e-6, ZBIN); hit = np.unique(np.clip(((P.X[idx[inl], 2] - zlo) / ZBIN).astype(int), 0, max(len(zb) - 1, 0)))
        f.update(inl=round(float(inl.mean()), 3), hcov=round(len(hit) / max(len(zb), 1), 3), dstd=round(float(d.std()), 3))
    else:
        f.update(inl=0.0, hcov=0.0, dstd=0.0)
    return f

def supported(f, thr=THR):

    if f['n'] < thr['n_min']:
        return True
    plane = f['inl'] >= thr['inl'] and f['hcov'] >= thr['hcov']
    struct = f['frac_bwf'] >= thr['frac_bwf'] and f['dens_bwf'] >= thr['dens_bwf']
    return plane or struct

def cands(S):
    cams = [np.asarray(fr['c2w'], float)[:3, 3][:2] for fr in S['frames'] if 'c2w' in fr]; cor = LineString(cams).buffer(8)
    out, allst = [], []
    for i, o in enumerate(S['objects']):
        if str(o.get('kind', '')).lower() in ('dynamic', 'human'): continue
        cat = str(o.get('category', ''))
        if not STRUCT.search(cat): continue
        G = geom(o)
        if G is None or G[0].is_empty: continue
        allst.append((i, G[0]))
        g, z0, z1 = G
        if CAT.match(cat) and g.area < 3 and 1 <= z1 - z0 <= 3 and g.intersects(cor):
            out.append((i, o, g, z0, z1))
    return out, allst

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--out'); ap.add_argument('--detect-only', action='store_true'); ap.add_argument('--features', action='store_true')
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    S = json.load(open(a.inp)); C, allst = cands(S)
    P = Pts(a.key) if C else None
    rows, rm = [], []
    for i, o, g, z0, z1 in C:
        f = features(P, g, z0, z1)
        others = [gg for j, gg in allst if j != i]
        dn = min([g.distance(gg) for gg in others], default=99.0)
        f.update(id=o['id'], cat=o.get('category'), isolated=bool(dn > 0.5), dnb=round(dn, 2), supported=bool(supported(f)),
                 src=str(o.get('provenance', ''))[:80])
        rows.append(f)
        if f['isolated'] and not f['supported']:
            rm.append(i)
    if a.features or a.detect_only:
        print(json.dumps(dict(label=a.label, key=a.key, n_cand=len(rows), n_unsup_iso=len(rm), items=rows)))
        return
    os.makedirs(a.out, exist_ok=True)
    rmset = set(rm)
    S2 = dict(S); S2['objects'] = [o for k, o in enumerate(S['objects']) if k not in rmset]
    json.dump(S2, open(os.path.join(a.out, 'scene.json'), 'w'))
    json.dump(dict(key=a.key, in_scene=a.inp, thr=THR, n_cand=len(rows), n_fix=len(rm), removed=[S['objects'][k]['id'] for k in rm], items=rows),
              open(os.path.join(a.out, 'm_smallblk_log.json'), 'w'), indent=1)
    print('SMALLBLK', a.key, len(rows), 'removed', [S['objects'][k]['id'] for k in rm])

if __name__ == '__main__':
    main()
