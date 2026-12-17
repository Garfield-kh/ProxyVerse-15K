#!/usr/bin/env python
"""d12b.py (TREE-CROWN, versioned check D12b = D12 veg 'env' under the gold-tally rule; wraps m_fill_ds.env_flags, frozen code
untouched).  D12 flags a tree instance when its top > LiDAR p97 + max(3 m, 50 %) (- 1 m DS margin) or its crown > 1.6 x the LiDAR width.
Waymo's top LiDAR stops at +2.4 deg, so real tall crowns fail it (gold v3.1b: 25/31 keys flagged).  D12b keeps D12 and adds camera
evidence per instance:
  cam points = camcache vegetation pixels (seg cls 1) x DA3 LiDAR-aligned depth, visible frames only (held-out frames never read),
  pixels in the top 3 image rows mark that frame as truncated for the columns they fall in;
  per instance: cam points within crown/2 + 2 m (plan) of the instance centre; per frame top = max height above the LiDAR ground
  (frames with < 10 points or truncated are skipped) -> cam_top = median, n = frames, spread = IQR / median; width = p3-p97 plan extent
  of the pooled points (both axes, max).
  camera evidence = n >= 3 and spread <= 0.15.
  bound_top   = max(p97 + max(3, 0.5 (p97 - g)) - 1.0, cam_top + 1.0)          (cam term only with camera evidence)
  bound_width = max(1.6 x LiDAR width, 1.2 x cam width)                        (cam term only with camera evidence)
CLI: d12b.py LABEL KEY SCENE  -> JSON line with D12 / D12b instance counts and the residual D12b flags with their reasons."""
import json, os, sys
import numpy as np
import cv2
from scipy.spatial import cKDTree
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, D + '/harness_gold_v3/ds/fill')
import m_fill_ds as F
CC = D + '/g4/camcache'; CO = D + '/g4/treecrown/camobs'
N_MIN, SPREAD_MAX, TOP_PAD, W_K = 3, 0.15, 1.0, 1.2


def cam_obs(key, C, stride=3, fmax=60):
    os.makedirs(CO, exist_ok=True); fn = f'{CO}/{key}.npz'
    if os.path.exists(fn):
        d = np.load(fn); return d['X'], d['fid'], d['trunc']
    fr = json.load(open(f'{F.MP.STG}/{key}/materials/cameras.json'))['frames']
    meta = json.load(open(f'{CC}/{key}/meta.json')); held = set(meta.get('heldout', []))
    vis = [i for i in range(len(fr)) if i not in held and os.path.exists(f'{CC}/{key}/depth/{i:05d}.npz')]
    vis = vis[::max(1, len(vis) // fmax)]
    Xs, fids, trs = [], [], []
    W, H = meta['width'], meta['height']
    for i in vis:
        cls = cv2.imread(f'{CC}/{key}/seg/{i:05d}_cls.png', cv2.IMREAD_UNCHANGED); dz = np.load(f'{CC}/{key}/depth/{i:05d}.npz')
        dep = dz['depth'].astype(np.float32); val = dz['valid'] > 0; hd, wd = dep.shape
        v, u = np.mgrid[0:hd:stride, 0:wd:stride]; v = v.ravel(); u = u.ravel()
        uf = np.minimum(((u + .5) * W / wd).astype(int), W - 1); vf = np.minimum(((v + .5) * H / hd).astype(int), H - 1)
        m = (cls[vf, uf] == 1) & val[v, u] & (dep[v, u] > 0.5) & (dep[v, u] < 120)
        if not m.any():
            continue
        K = np.asarray(fr[i]['K'], float); T = np.asarray(fr[i]['c2w'], float)
        px = (u[m] + .5) * W / wd; py = (v[m] + .5) * H / hd; d = dep[v[m], u[m]]
        dc = np.stack([(px - K[0, 2]) / K[0, 0], (py - K[1, 2]) / K[1, 1], np.ones_like(px)], 1)
        X = T[:3, 3] + (dc @ T[:3, :3].T) * d[:, None]
        Xs.append(X.astype(np.float32)); fids.append(np.full(len(X), i, np.int32)); trs.append((vf[m] < 3))
    X = np.concatenate(Xs) if Xs else np.zeros((0, 3), np.float32); fid = np.concatenate(fids) if fids else np.zeros(0, np.int32)
    tr = np.concatenate(trs) if trs else np.zeros(0, bool)
    np.savez_compressed(fn, X=X, fid=fid, trunc=tr)
    return X, fid, tr


class CamEv:
    def __init__(self, key, C):
        self.X, self.fid, self.tr = cam_obs(key, C); self.C = C
        self.kd = cKDTree(self.X[:, :2]) if len(self.X) else None
        self.h = self.X[:, 2] - C.ground(self.X[:, :2].astype(float)) if len(self.X) else np.zeros(0)

    def tree(self, xy, crown):
        if self.kd is None:
            return None
        idx = self.kd.query_ball_point(np.asarray(xy, float), crown / 2 + 2.0)
        if len(idx) < 10:
            return None
        idx = np.asarray(idx); f = self.fid[idx]; h = self.h[idx]; tr = self.tr[idx]; tops = []
        for q in np.unique(f):
            mm = f == q
            if mm.sum() < 10 or tr[mm].any():
                continue
            tops.append(float(h[mm].max()))
        if not tops:
            return dict(n=0)
        tops = np.array(tops); med = float(np.median(tops)); spr = float((np.percentile(tops, 75) - np.percentile(tops, 25)) / max(med, 1e-3))
        P = self.X[idx, :2]; wdt = float(max(np.ptp(np.percentile(P[:, 0], [3, 97])), np.ptp(np.percentile(P[:, 1], [3, 97]))))
        return dict(n=int(len(tops)), cam_top=round(med, 2), spread=round(spr, 3), cam_w=round(wdt, 2), ok=bool(len(tops) >= N_MIN and spr <= SPREAD_MAX))


def env_flags_b(S, C, key, ce=None, detail=False):
    """= m_fill_ds.env_flags (same instances, same LiDAR terms, same DS margin) + the D12b camera terms"""
    if D + '/code' not in sys.path:
        sys.path.insert(0, D + '/code')
    import obj_cmp as OC
    ce = ce or CamEv(key, C)
    items = []
    for o in S['objects']:
        c = str(o.get('category', ''))
        if o.get('kind') == 'dynamic' or OC.SKIP_RE.search(c):
            continue
        pp = OC.obj_pts(o)
        if pp is not None:
            items.append(dict(id=o.get('id'), cat=c, lo=pp.min(0), hi=pp.max(0)))
    cams = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S.get('frames', []) if 'c2w' in f])
    out, det = [], []
    for t in OC.near(F.trees_noskip(OC, items), cams):
        idx = C.kP().query_ball_point(t['xy'], t['crown'] / 2 + 1.0)
        if len(idx) < 30:
            continue
        idx = np.asarray(idx); z = C.P[idx, 2]; g = float(C.ground(np.asarray(t['xy'], float))[0])
        if (z > g + 2.0).sum() < 30:
            continue
        e97 = float(np.percentile(z, 97)); pts = C.P[idx][z > g + 2.0, :2]
        lw = float(max(np.percentile(pts[:, 0], 97) - np.percentile(pts[:, 0], 3), np.percentile(pts[:, 1], 97) - np.percentile(pts[:, 1], 3)))
        btop = e97 + max(3.0, 0.5 * max(e97 - g, 0.0)) - 1.0; bw = 1.6 * max(lw, 0.5)
        f_top, f_w = t['top'] > btop, t['crown'] > bw
        if not (f_top or f_w):
            continue
        cv = ce.tree(t['xy'], t['crown'])
        if cv and cv.get('ok'):
            btop = max(btop, g + cv['cam_top'] + TOP_PAD); bw = max(bw, W_K * cv['cam_w'])
        f2_top, f2_w = t['top'] > btop, t['crown'] > bw
        if f2_top or f2_w:
            out.append(tuple(t['ids']))
        det.append(dict(ids=list(map(str, t['ids']))[:4], d12=True, d12b=bool(f2_top or f2_w), top=round(t['top'] - g, 1), lid_top=round(e97 - g, 1),
                        crown=round(t['crown'], 1), lw=round(lw, 1), why=('top ' if f_top else '') + ('width' if f_w else ''), cam=cv,
                        why_b=('top ' if f2_top else '') + ('width' if f2_w else '')))
    return (out, det) if detail else out


def main():
    lab, key, path = sys.argv[1:4]
    S = json.load(open(path)); C = F.MP.Ctx(S, key)
    d12 = F.env_flags(S, C); out, det = env_flags_b(S, C, key, detail=True)
    res = [x for x in det if x['d12b']]
    from collections import Counter
    print(json.dumps(dict(label=lab, key=key, D12=len(d12), D12b=len(out), d12_why=dict(Counter(x['why'] for x in det)),
                          d12b_why=dict(Counter(x['why_b'] for x in res)),
                          cam_ok=sum(1 for x in det if x['cam'] and x['cam'].get('ok')), resid=res[:6])), flush=True)


if __name__ == '__main__':
    main()
