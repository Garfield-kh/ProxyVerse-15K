#!/usr/bin/env python3
"""sp_detect.py SCENE KEY OUT.json [--crops DIR] (physai_pole_v41: detection of missing traffic signs / signal lights, rules only)
v4: flush also requires the fraction of outer-ring pixels with LiDAR returns (cov, multi-frame median) >= 0.05 -- when the ring is mostly sky / empty, a few points on the sign's own post / edge do not count as flush.
v3 (after a 20-segment spot check of sp): context rule flush -- if more than half the LiDAR points in the ring around the sign blob (top/left/right 2-5 px, pole/sign/light pixels removed) are at the sign's depth, it is attached to a facade / vehicle body / advertising column / box, not a missing road sign (why=flush). SP_CTX=0 restores v2 behaviour (only extra diagnostic fields).
Photo segmentation (SegFormer Cityscapes 7=traffic sign, 6=traffic light) connected components per frame x real LiDAR depth in the same frame (sensor_depth, x0.001 m)
-> one 3-D observation per blob (centre, width, height, bottom, colour) -> 1.2 m clustering across frames, >= 3 frames = one real sign/light.
Compared with the current scene: sign/pole parts within 1 m = existing; inside a building/wall/tree box = ignored; pole only without sign = plate_only; nothing = missing."""
import json, os, sys, glob, numpy as np, cv2, collections
from scipy.spatial import cKDTree
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
POLELIKE = {'pole','traffic light','traffic_light','sign','traffic_sign','signal arm','fixture','beam','street lamp','utility pole','signal','lamp'}
SOLID = {'building','wall','tree','bare tree','palm tree','shelter','canopy','kiosk','bridge','roof','column','hedge','container'}
CTX = os.environ.get('SP_CTX', '1') == '1'          # v3 context rule switch (default on; SP_CTX=0 = v2 behaviour with extra diagnostic fields only)
# v3 uses only flush (on the 20-segment spot check: errors 14->2, correct ones down 11/68); enclosed / vring only write diagnostic fields, threshold 9 = disabled
FLUSH_T = float(os.environ.get('SP_FLUSH_T', '0.5')); COV_T = float(os.environ.get('SP_COV_T', '0.05')); ENC_T = float(os.environ.get('SP_ENC_T', '9')); RW = int(os.environ.get('SP_RW', '6')); VRING_T = float(os.environ.get('SP_VRING_T', '9'))
def aabbs(o):
    out = []
    items = o.get('parts') or [b for b in (o.get('boxes') or []) if isinstance(b, dict) and b.get('frame') == -1]
    for p in items:
        if p.get('center') is None or p.get('size') is None: continue
        c = np.asarray(p['center'], float); e = np.abs(np.asarray(p.get('R') or np.eye(3), float)) @ (np.asarray(p['size'], float) / 2)
        out.append((c - e, c + e))
    if not out and o.get('poly'):
        q = np.asarray(o['poly'], float); z0 = q[:, 2].min() if q.shape[1] > 2 else -1e3
        out.append((np.r_[q[:, :2].min(0), z0], np.r_[q[:, :2].max(0), z0 + float(o.get('height', 3))]))
    return out
def dist_box(p, lo, hi):
    return float(np.linalg.norm(np.maximum(0, np.maximum(lo - p, p - hi))))
def main(scene, key, outp, crops=''):
    S = json.load(open(scene)); m = f'{ST}/{key}/materials'
    cams = json.load(open(m + '/cameras.json'))['frames']
    P = np.load(m + '/points.npz')['P'].astype(np.float64)
    g = np.floor(P[:, :2] / 2).astype(np.int64); gd = collections.defaultdict(list)
    for (a, b), zz in zip(map(tuple, g), P[:, 2]): gd[(a, b)].append(zz)
    gk = []; gz = []
    for k, v in gd.items():
        if len(v) < 8: continue
        v = np.asarray(v); q = np.percentile(v, 5); lo = v[(v >= q - .3) & (v <= q + .3)]
        if len(lo) >= 8 and np.percentile(lo, 90) - np.percentile(lo, 10) <= .3: gk.append(k); gz.append(q)
    GT = cKDTree((np.array(gk) + .5) * 2) if gk else None; gz = np.array(gz)   # no crash when there is no valid ground cell; clusters are all recorded as no_ground
    def ground(xy):
        if GT is None: return None
        d, j = GT.query(xy, k=4); j = j[d < 4]
        return float(np.median(gz[j])) if len(j) else None
    T = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in cams])
    obs = []
    for fp in sorted(glob.glob(m + '/sensor_depth/*.png')):
        gi = int(os.path.basename(fp)[:-4])
        sp = f'{m}/labels/seg/{gi:05d}.png'
        if not os.path.exists(sp): continue
        D = cv2.imread(fp, -1).astype(np.float32) * 0.001; H, W = D.shape
        sg = cv2.resize(cv2.imread(sp, -1), (W, H), interpolation=cv2.INTER_NEAREST)
        F = cams[gi]; K = np.asarray(F['K'], float) * (W / 1024.); K[2, 2] = 1; c2w = np.asarray(F['c2w'], float)
        img = None
        for cls in (7, 6):
            mk = (sg == cls).astype(np.uint8)
            if mk.sum() < 6: continue
            n, lab, stt, cen = cv2.connectedComponentsWithStats(mk, 8)
            for j in range(1, n):
                x0, y0, w, h, a = stt[j]
                if a < 6: continue
                if x0 <= 1 or y0 <= 1 or x0 + w >= W - 1 or y0 + h >= H - 1: continue   # v2: drop blobs touching the image border (truncated; centre and size unreliable)
                cm = lab == j; ce = cv2.erode(cm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                if ce.sum() >= 3: cm2 = ce
                else: cm2 = cm
                d = D[cm2]; d = d[(d > 0.5) & (d < 60)]
                if len(d) < 3: continue
                dm = float(np.median(d[d <= np.median(d) * 1.1]))
                if (np.percentile(d, 75) - np.percentile(d, 25)) / dm > 0.15: continue
                u, v = cen[j]
                def up(uu, vv):
                    pc = np.array([(uu - K[0, 2]) / K[0, 0] * dm, (vv - K[1, 2]) / K[1, 1] * dm, dm])
                    return c2w[:3, :3] @ pc + c2w[:3, 3]
                X = up(u, v); zb = up(u, y0 + h)[2]; zt = up(u, y0)[2]
                if img is None: img = cv2.imread(f'{m}/frames_all/{gi:05d}.jpg')
                rgb = [0.5, 0.5, 0.5]
                if img is not None:
                    big = cv2.resize(cm.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
                    rgb = (img[big][:, ::-1].mean(0) / 255.).round(3).tolist()
                # v3: surrounding context (ring 2-5 px around the sign blob, only top/left/right, not below the blob where the pole is; pole/sign/light pixels removed)
                #   flush = fraction of ring pixels with LiDAR whose depth equals the sign's (|delta|<max(0.5 m, 6%)): a "sign" on a facade / vehicle body / advertising column / umbrella has a surface at the same depth right behind it; a free-standing road sign has distant background.
                #   vring = fraction of ring pixels segmented as vehicle (car/truck/bus/train).
                rg = (cv2.dilate(cm.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~(cv2.dilate(cm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                rg[min(H, y0 + h):, :] = False
                rg &= ~np.isin(sg, (5, 6, 7))
                rd = D[rg]; ok = (rd > 0.5) & (rd < 80)
                flush = round(float((np.abs(rd[ok] - dm) < max(0.5, 0.06 * dm)).mean()), 3) if ok.sum() >= 4 else None
                cov = round(float(ok.mean()), 3) if len(ok) else 0.   # v4: fraction of outer-ring pixels with LiDAR returns (sky / empty space has none)
                vring = round(float(np.isin(sg[rg], (13, 14, 15, 16)).mean()), 3) if rg.sum() else 0.
                # per side: three bands top / left / right (width RW px), each with its own flush (None if < 3 LiDAR points)
                fs = []
                okm = (D > 0.5) & (D < 80) & ~np.isin(sg, (5, 6, 7))
                for (ya, yb, xa, xb) in ((y0 - RW, y0 - 1, x0, x0 + w), (y0, y0 + h, x0 - RW, x0 - 1), (y0, y0 + h, x0 + w + 1, x0 + w + RW)):
                    ya, yb, xa, xb = max(0, ya), min(H, yb), max(0, xa), min(W, xb)
                    if yb <= ya or xb <= xa: fs.append(None); continue
                    q = D[ya:yb, xa:xb][okm[ya:yb, xa:xb]]
                    fs.append(round(float((np.abs(q - dm) < max(0.5, 0.06 * dm)).mean()), 3) if len(q) >= 3 else None)
                obs.append(dict(f=gi, cls=cls, X=X.round(3).tolist(), d=round(dm, 2), flush=flush, cov=cov, vring=vring, fs=fs, w=round(w * dm / K[0, 0], 2), h=round(h * dm / K[1, 1], 2), zb=round(float(zb), 2), zt=round(float(zt), 2),
                                px=int(a), bb=[int(x0 * 1024 / W), int(y0 * 1024 / W), int((x0 + w) * 1024 / W), int((y0 + h) * 1024 / W)], rgb=rgb, cam=c2w[:3, 3].round(2).tolist()))
    # clustering
    R = dict(key=key, n_obs=len(obs), clusters=[])
    if obs:
        X = np.array([o['X'] for o in obs]); par = list(range(len(obs)))
        def fd(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        for i, j in cKDTree(X).query_pairs(1.2):
            if obs[i]['cls'] == obs[j]['cls']: par[fd(i)] = fd(j)
        grp = collections.defaultdict(list)
        for i in range(len(obs)): grp[fd(i)].append(i)
        objs = [(o, o.get('category'), aabbs(o)) for o in S['objects'] if o.get('kind') != 'dynamic']
        for ii in grp.values():
            fr = sorted(set(obs[i]['f'] for i in ii))
            if len(fr) < 3: continue
            O = [obs[i] for i in ii]; c = np.median(np.array([o['X'] for o in O]), 0)
            w = float(np.percentile([o['w'] for o in O], 30)); h = float(np.percentile([o['h'] for o in O], 30))   # v2: 30th percentile (segmentation blobs merge adjacent signs/poles and are too large)
            zb = float(np.median([o['zb'] for o in O])); zt = float(np.median([o['zt'] for o in O]))
            g0 = ground(c[:2]); dtraj = float(np.min(np.linalg.norm(T[:, :2] - c[:2], axis=1)))
            near_pl = []; near_pole = []; inside = []
            for o, cat, bbs in objs:
                for lo, hi in bbs:
                    dd = dist_box(c, lo, hi)
                    if cat in POLELIKE and dd < 1.0: near_pl.append(o['id'])
                    if cat in POLELIKE and np.linalg.norm(np.maximum(0, np.maximum(lo[:2] - c[:2], c[:2] - hi[:2]))) < 1.0 and (hi - lo)[:2].max() < 0.6: near_pole.append(o['id'])
                    if cat in SOLID and dd < 0.3: inside.append((cat, o['id']))
            why = []
            if near_pl: why.append('has')
            if inside: why.append('inside_' + inside[0][0].replace(' ', '_'))
            if g0 is None: why.append('no_ground')
            elif zb - g0 < 0.3 or zt - g0 > 9: why.append('height')
            if dtraj < 1.5: why.append('on_path')
            if w > 4.5 or h > 3.5: why.append('large')
            fl = [o['flush'] for o in O if o['flush'] is not None]
            flush = round(float(np.median(fl)), 3) if len(fl) >= 2 else None
            vring = round(float(np.median([o['vring'] for o in O])), 3)
            fsm = []
            for t in range(3):
                q = [o['fs'][t] for o in O if o['fs'][t] is not None]
                fsm.append(round(float(np.median(q)), 3) if len(q) >= 2 else None)
            fv = [x for x in fsm if x is not None]
            enc = len(fv) >= 2 and min(fv) >= ENC_T                    # all sides with data (>= 2) touch a surface at the same depth = enclosed by a surface
            if CTX and enc: why.append('enclosed')
            cov = round(float(np.median([o['cov'] for o in O])), 3)
            if CTX and flush is not None and flush >= FLUSH_T and cov >= COV_T: why.append('flush')   # v4: mostly empty ring (low cov) does not count as flush
            if CTX and vring >= VRING_T: why.append('on_vehicle')
            best = max(O, key=lambda o: o['px'])
            col = np.median(np.array([o['rgb'] for o in O]), 0).round(3).tolist()
            R['clusters'].append(dict(cls=int(O[0]['cls']), c=c.round(3).tolist(), nf=len(fr), frames=fr, w=round(w, 2), h=round(h, 2), zb=round(zb, 2), zt=round(zt, 2),
                                      ground=None if g0 is None else round(g0, 2), dtraj=round(dtraj, 1), near=sorted(set(near_pl))[:3], pole=sorted(set(near_pole))[:2], inside=inside[:2],
                                      rgb=col, flush=flush, cov=cov, nflush=len(fl), vring=vring, fsides=fsm, enclosed=bool(enc), best=dict(f=best['f'], bb=best['bb'], d=best['d']), cams=[o['cam'] for o in O], why=why, missing=not why))
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True); json.dump(R, open(outp + '.new', 'w')); os.replace(outp + '.new', outp)
    C = R['clusters']; W = collections.Counter(w for c in C for w in c['why'])
    print(key, 'obs', len(obs), 'clusters', len(C), 'missing', sum(c['missing'] for c in C), dict(W))
    if crops:
        os.makedirs(crops, exist_ok=True)
        for n, c in enumerate(C):
            b = c['best']; im = cv2.imread(f'{m}/frames_all/{b["f"]:05d}.jpg'); x0, y0, x1, y1 = b['bb']
            cv2.rectangle(im, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (0, 0, 255) if c['missing'] else (0, 255, 0), 2)
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2; r = max(60, 3 * max(x1 - x0, y1 - y0))
            cr = im[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r]
            cv2.imwrite(f'{crops}/{n:03d}_{"M" if c["missing"] else "_".join(c["why"])}_f{b["f"]}.jpg', cr)
if __name__ == '__main__':
    a = sys.argv[1:]; cr = ''
    if '--crops' in a: i = a.index('--crops'); cr = a[i + 1]; a = a[:i] + a[i + 2:]
    main(*a[:3], crops=cr)
