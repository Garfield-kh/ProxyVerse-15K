#!/usr/bin/env python3
"""cls_probe.py SCENE KEY OUTDIR [--nocrop] (physai_cls_v41 per-class changes: rules pick suspicious objects + crops)
Building/house/wall/fence objects (height >= 1.5 m, <= 40 m from the trajectory) z-buffered with all non-ground objects (every FSTEP frames, 512x288); only pixels where this object is the nearest surface:
photo segmentation (Cityscapes) distribution, visible pixels, box. Suspicious = photo building-wall fraction < 0.55 / thin panel (short side <= 0.8) / tall thin column / small building / already a fence.
For each suspicious object pick the 2 frames with the most visibility, >= 12 frames apart, and crop photos with a red box (no crop with --nocrop, used for gold). Outputs OUTDIR/cand.json, OUTDIR/crop/*.jpg."""
import json, os, sys, glob, numpy as np, cv2
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_wall_v40')
sys.path.insert(0, D); import pwall_fix_final as PW
FSTEP = int(os.environ.get('CP_FSTEP', 3)); MAXC = int(os.environ.get('CP_MAXC', 12)); MINPX = int(os.environ.get('CP_MINPX', 600))
CATS = ('building', 'house', 'wall', 'fence')
FLAT = ('terrain', 'road', 'ground', 'sidewalk', 'marking', 'curb', 'crosswalk', 'lane', 'parking', 'grass')
SEGG = {'bw': (2, 3), 'fence': (4,), 'veg': (8,), 'signpole': (5, 6, 7), 'veh': (13, 14, 15, 16, 17, 18), 'sky': (10,), 'flat': (0, 1, 9), 'person': (11, 12)}
def main(sin, key, out, nocrop=False):
    S = json.load(open(sin)); st = f'{PW.ST}/{key}/materials'; os.makedirs(out + '/crop', exist_ok=True)
    br = []
    for fp in sorted(glob.glob(st + '/frames_all/*.jpg'))[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    day = bool(br) and float(np.median(br)) >= 70
    CAM = np.array([np.asarray(f['c2w'], float)[:2, 3] for f in S['frames']])
    def near(g):
        P = np.vstack([g[2], g[2].mean(0)[None]]); return float(np.sqrt(((P[:, None, :] - CAM[None, ::5, :]) ** 2).sum(-1)).min())
    allo = [o for o in S['objects'] if (o.get('poly') or o.get('parts')) and str(o.get('category')).lower() not in FLAT]
    cand = []
    for k, o in enumerate(allo):
        if str(o.get('category')).lower() not in CATS: continue
        g = PW.geom(o)
        if g is None or g[1] - g[0] < 1.5: continue
        dn = near(g)
        if dn > 40: continue
        from shapely.geometry import MultiPoint
        area = float(MultiPoint([tuple(p) for p in g[2]]).convex_hull.area)
        cand.append(dict(k=k, id=o['id'], cat=str(o['category']).lower(), z0=g[0], h=g[1] - g[0], smin=g[3], smax=g[4], area=area, dnear=dn, rep='poly' if o.get('poly') else 'parts'))
    res = dict(key=key, day=day, src=sin, n_frames=len(S['frames']), cands=[])
    if not cand or not day:
        json.dump(res, open(out + '/cand.json', 'w'), ensure_ascii=False, indent=1); print(key, 'skip', len(cand), day); return
    W, H = 512, 288; kix = {c['k']: i for i, c in enumerate(cand)}; amap = np.full(len(allo) + 1, -1)
    for c in cand: amap[c['k']] = kix[c['k']]
    NF = len(S['frames']); PX = np.zeros((len(cand), NF), np.int32); HIST = np.zeros((len(cand), 20), np.int64); BB = {}
    DEP = np.zeros((len(cand), NF), np.float32)
    for f in range(0, NF, FSTEP):
        sp = f'{st}/labels/seg/{f:05d}.png'
        if not os.path.exists(sp): continue
        ID, DZ, RX, RY, c2w = PW.zbuf(S, f, allo, W, H)
        ii = amap[np.where(ID >= 0, ID, len(allo))]; mo = (ii >= 0) & (DZ < 60)
        if not mo.any(): continue
        sg = cv2.resize(cv2.imread(sp, -1), (W, H), interpolation=cv2.INTER_NEAREST); sg = np.where(sg > 18, 19, sg)
        for ci in np.unique(ii[mo]):
            m = mo & (ii == ci); n = int(m.sum()); PX[ci, f] = n
            HIST[ci] += np.bincount(sg[m].ravel(), minlength=20)[:20]
            ys, xs = np.nonzero(m); BB[(int(ci), f)] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]; DEP[ci, f] = float(np.median(DZ[m]))
    for ci, c in enumerate(cand):
        tot = max(1, int(HIST[ci].sum())); fr = {g: float(sum(HIST[ci][j] for j in ids)) / tot for g, ids in SEGG.items()}
        c['seg'] = {g: round(v, 3) for g, v in fr.items()}; c['pxtot'] = int(PX[ci].sum()); c['pxmax'] = int(PX[ci].max())
        sus = []
        if fr['bw'] < 0.55: sus.append('seg')
        if c['smin'] <= 0.8 and c['h'] >= 1.5: sus.append('thin')
        if c['smax'] <= 4.0 and c['h'] >= 1.5 * c['smax']: sus.append('slender')
        if c['cat'] in ('building', 'house') and c['area'] <= 60: sus.append('small')
        if c['cat'] == 'fence': sus.append('fence')
        c['sus'] = sus
        # two frames: most visible, >= 12 frames apart, box not touching the border everywhere
        order = [int(f) for f in np.argsort(-PX[ci]) if PX[ci, f] >= MINPX]
        pick = []
        for f in order:
            b = BB[(ci, f)]
            if (b[2] - b[0]) >= W - 4 and (b[3] - b[1]) >= H - 4: continue
            if all(abs(f - p) >= 12 for p in pick): pick.append(f)
            if len(pick) == 2: break
        c['frames'] = pick; c['bbox'] = [BB[(ci, f)] for f in pick]; c['depth'] = [round(float(DEP[ci, f]), 1) for f in pick]
        for kk in ('z0', 'h', 'smin', 'smax', 'area', 'dnear'): c[kk] = round(float(c[kk]), 2)
    sel = [c for c in cand if c['sus'] and len(c['frames']) == 2]
    sel.sort(key=lambda c: -c['pxmax']); sel = sel[:MAXC]
    for c in cand: c['selected'] = c in sel
    if not nocrop:
        for c in sel:
            for j, f in enumerate(c['frames']):
                im = cv2.imread(f'{st}/frames_all/{f:05d}.jpg')
                if im is None: continue
                sc = im.shape[1] / W; x0, y0, x1, y1 = [v * sc for v in c['bbox'][j]]
                bw, bh = x1 - x0, y1 - y0; mx = max(0.6 * bw, 120); my = max(0.6 * bh, 90)
                X0, Y0 = int(max(0, x0 - mx)), int(max(0, y0 - my)); X1, Y1 = int(min(im.shape[1], x1 + mx)), int(min(im.shape[0], y1 + my))
                cr = im[Y0:Y1, X0:X1].copy(); cv2.rectangle(cr, (int(x0 - X0), int(y0 - Y0)), (int(x1 - X0), int(y1 - Y0)), (0, 0, 255), 3)
                s2 = 768 / max(cr.shape[:2]); cr = cv2.resize(cr, None, fx=s2, fy=s2) if s2 < 1 else cr
                cv2.imwrite(f"{out}/crop/{c['id']}__{f}.jpg", cr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    res['cands'] = cand
    json.dump(res, open(out + '/cand.json.new', 'w'), ensure_ascii=False, indent=1); os.replace(out + '/cand.json.new', out + '/cand.json')
    print(key, 'cand', len(cand), 'sel', len(sel))
if __name__ == '__main__': main(sys.argv[1], sys.argv[2], sys.argv[3], '--nocrop' in sys.argv)
