#!/usr/bin/env python
"""GATENET bldcov.py: building coverage of DS LiDAR building evidence -- DS data only (gate_ds mat_fp/<key>/mat/data/bld_pts.npy =
LiDAR points labelled building from the DS staging, built by mk_mat_gt2b; never gold scene data).
  cov(scene) = fraction of LiDAR building points (xy within MARGIN m of a building part footprint AND z <= part top + ZTOL) over all bld points
  python bldcov.py KEY SCENE [SCENE2 ...]  -> json {scene: {cov, n_pts, n_bld}}"""
import os
import json, sys, numpy as np
G = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds')
MARGIN, ZTOL, NMAX = 1.0, 1.5, 60000


def parts(o):
    for f in ('parts', 'boxes'):
        v = o.get(f)
        if isinstance(v, str):
            try: v = json.loads(v.replace("'", '"'))
            except Exception: v = None
        if v:
            out = [p for p in v if p.get('center') and p.get('size')]
            if out: return out
    return []


def L(v):
    if isinstance(v, str):
        try: return json.loads(v.replace("'", '"'))
        except Exception: return None
    return v


def pip(Q, xy):
    """even-odd point in polygon (numpy)"""
    x, y = Q[:, 0][:, None], Q[:, 1][:, None]; a, b = xy[None], np.roll(xy, -1, 0)[None]
    c = ((a[..., 1] > y) != (b[..., 1] > y)) & (x < (b[..., 0] - a[..., 0]) * (y - a[..., 1]) / np.where(b[..., 1] - a[..., 1] == 0, 1e-12, b[..., 1] - a[..., 1]) + a[..., 0])
    return (c.sum(1) % 2) == 1


def poly_hit(P, poly, top, ztest):
    xy = np.asarray(poly, float)[:, :2]
    if len(xy) < 3: return np.zeros(len(P), bool)
    lo, hi = xy.min(0) - MARGIN, xy.max(0) + MARGIN
    m = (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])
    h = np.zeros(len(P), bool); idx = np.where(m)[0]
    if not len(idx): return h
    Q = P[idx, :2]; ins = pip(Q, xy)
    a, b = xy, np.roll(xy, -1, 0); d = b - a; L2 = np.maximum((d ** 2).sum(1), 1e-9)
    t = np.clip(((Q[:, None, :] - a[None]) * d[None]).sum(2) / L2[None], 0, 1)
    dist = np.sqrt((((a[None] + t[..., None] * d[None]) - Q[:, None, :]) ** 2).sum(2)).min(1)
    ok = ins | (dist <= MARGIN)
    if ztest: ok &= P[idx, 2] <= top + ZTOL
    h[idx] = ok; return h


def cov(key, scene, P, ztest=True):
    s = json.load(open(scene)); objs = [o for o in s['objects'] if o.get('category') == 'building']
    B = [p for o in objs for p in parts(o)]
    hit = np.zeros(len(P), bool)
    for o in objs:
        if parts(o) or not o.get('poly'): continue
        poly = L(o['poly']); 
        if not poly: continue
        top = min(q[2] for q in poly) + float(o.get('height') or 0)
        hit |= poly_hit(P, poly, top, ztest); B.append('poly')
    for p in B:
        if p == 'poly': continue
        c = np.asarray(p['center'], float); sz = np.asarray(p['size'], float); R = np.asarray(p.get('R') or np.eye(3), float)
        q = (P - c) @ R          # local coords (columns of R = box axes)
        h = np.abs(q[:, 0]) <= sz[0] / 2 + MARGIN
        h &= np.abs(q[:, 1]) <= sz[1] / 2 + MARGIN
        if ztest: h &= P[:, 2] <= c[2] + sz[2] / 2 + ZTOL
        hit |= h
    return dict(cov=float(hit.mean()) if len(P) else None, n_pts=int(len(P)), n_bld=len(B))


if __name__ == '__main__':
    key = sys.argv[1]
    P = np.load(f'{G}/mat_fp/{key}/mat/data/bld_pts.npy')[:, :3].astype(float)
    if len(P) > NMAX: P = P[np.random.default_rng(0).choice(len(P), NMAX, replace=False)]
    zt = '--noz' not in sys.argv
    print(json.dumps({sc: cov(key, sc, P, zt) for sc in sys.argv[2:] if not sc.startswith('--')}))
