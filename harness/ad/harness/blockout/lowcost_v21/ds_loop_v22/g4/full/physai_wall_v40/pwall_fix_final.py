#!/usr/bin/env python3
"""pwall_fix.py SCENE_IN SCENE_OUT KEY [--dry] [--log LOG.json]
(PhysicalAI-AV specific optimization: large grey walls / grey blocks. Rules + sensors / pseudo-labels only, no large model calls. Only lower, delete, or change categories; never add anything.)
Objects: category in {wall, building, house, fence}. Per frame (every 4 frames) render per-pixel object depth q (z-buffer) and compare with three things:
  Photo segmentation labels/seg (Cityscapes 19 classes), fused depth labels/depth (drop pixels occluded by objects in front), true LiDAR depth sensor_depth (128 beams).
For each object, count unoccluded pixels per 0.5 m height-above-bottom layer by category: S building/wall/fence at same depth / T sky or photo clearly farther (see-through) / V vegetation at same depth / O other at same depth (v2);
Also count LiDAR SUP (hits the surface) / THRU (passes through and hits behind).
Rules (day = median brightness of upper half of photo >=70; at night use only D2):
 D1 remove: day, SKY+GND >=85%, BW+FEN <8%, LiDAR SUP < max(50, 0.2*THRU) -- fake buildings drawn in the sky/on empty ground.
 D2 remove: LiDAR THRU >=300 and >=5x SUP (night >=500 and >=8x SUP); by day also require BW+FEN <30% -- fake buildings the LiDAR passes straight through.
 D3 remove: day, thick block (footprint short side >3 m), VEG >=75%, BW+FEN <10% -- tree clusters taken as buildings (trees have separate tree objects).
 C change class: day, thin block (short side <=3 m), VEG >=75%, BW+FEN <10% -> category=hedge, height no more than max(LiDAR p95, 1.2 m).
 A lower: day, cut away contiguous "definitely not building/wall" layers from top down (layer pixels >=30; building: SKY >=70%; wall/fence: SKY+VEG >=80% and BW+FEN <10%);
        new top >= LiDAR floor (>=20 LiDAR points with height above bottom >0.3 m within footprint expanded by 1 m -> p95+0.3); minimum wall 0.8 m / building 2.5 m;
        Only change if cut >=1 m and >=15%; if the object has a non-upright part above the new top -> do not change.
 Evidence: object unoccluded pixels <400 -> do not change.
write .new then mv; reject output = input; add pwall_v41 to provenance; objects already carrying pwall_v41 are skipped."""
import json, os, sys, glob, copy, numpy as np, cv2
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
sys.path.insert(0, G4 + '/wall_v40'); import idbuf
from scipy.spatial import cKDTree
CATS = ('wall', 'building', 'house', 'fence')
NB = 80
GRP = np.full(256, 6, np.int64)
for a, b in ((2, 0), (3, 0), (4, 1), (8, 2), (10, 3), (0, 4), (1, 4), (9, 4), (13, 5), (14, 5), (15, 5), (16, 5), (17, 5), (18, 5)): GRP[a] = b
def zbuf(S, f, objs, W, H):
    Fr = S['frames'][f]; K = np.asarray(Fr['K'], float).copy(); sc = W / float(S['width']); K[:2] *= sc
    c2w = np.asarray(Fr['c2w'], float); w2c = np.linalg.inv(c2w)
    ID = np.full((H, W), -1, np.int32); DZ = np.full((H, W), np.inf, np.float32)
    uu, vv = np.meshgrid(np.arange(W), np.arange(H)); RX = (uu - K[0, 2]) / K[0, 0]; RY = (vv - K[1, 2]) / K[1, 1]
    for oi, o in enumerate(objs):
        for q in idbuf.obj_faces(o):
            Y = q @ w2c[:3, :3].T + w2c[:3, 3]
            if (Y[:, 2] < 0.3).all(): continue
            n = np.cross(Y[1] - Y[0], Y[2] - Y[0]); nn = np.linalg.norm(n)
            if nn < 1e-6: continue
            n /= nn; c0 = float(n @ Y[0]); Yc = idbuf.clip_near(Y)
            if len(Yc) < 3: continue
            uv = np.c_[K[0, 0] * Yc[:, 0] / Yc[:, 2] + K[0, 2], K[1, 1] * Yc[:, 1] / Yc[:, 2] + K[1, 2]]; uv = np.clip(uv, -4 * W, 5 * W)
            m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(uv * 8).astype(np.int32)], 1, shift=3); mm = m > 0
            if not mm.any(): continue
            den = n[0] * RX[mm] + n[1] * RY[mm] + n[2]
            z = np.where(np.abs(den) > 1e-4, c0 / den, np.inf).astype(np.float32)
            ok = (z > 0.3) & (z < DZ[mm]); ys, xs = np.nonzero(mm); ID[ys[ok], xs[ok]] = oi; DZ[ys[ok], xs[ok]] = z[ok]
    return ID, DZ, RX, RY, c2w
def upright(p):
    R = np.asarray(p.get('R') or np.eye(3), float); return abs(R[2, 2]) > 0.99
def part_corners(p):
    c = np.asarray(p['center'], float); s = np.asarray(p['size'], float) / 2; R = np.asarray(p.get('R') or np.eye(3), float)
    return np.array([c + R @ (np.array([x, y, z]) * s) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
def geom(o):
    """z0, z1, footprint point set (Nx2), short side"""
    if o.get('poly'):
        P = np.asarray(o['poly'], float); z0 = float(P[:, 2].min()) if P.shape[1] > 2 else 0.0; XY = P[:, :2]
        z1 = z0 + float(o.get('height') or 0)
    else:
        ps = [p for p in (o.get('parts') or []) if p.get('center') is not None and p.get('size') is not None]
        if not ps: return None
        C = np.concatenate([part_corners(p) for p in ps]); z0 = float(C[:, 2].min()); z1 = float(C[:, 2].max()); XY = C[:, :2]
    r = cv2.minAreaRect(XY.astype(np.float32)); return z0, z1, XY, float(min(r[1])), float(max(r[1]))
def main(sin, sout, key, dry=False, logp=None):
    if os.path.exists(sout) and os.path.samefile(sin, sout) or os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    S = json.load(open(sin)); st = f'{ST}/{key}/materials'
    objs = [o for o in S['objects'] if str(o.get('category')).lower() in CATS and (o.get('poly') or o.get('parts')) and not (isinstance(o.get('provenance'), dict) and 'pwall_v41' in o['provenance'])]
    G = [geom(o) for o in objs]; keep = [i for i, g in enumerate(G) if g is not None and g[1] - g[0] > 0.2]
    CAM = np.array([np.asarray(f['c2w'], float)[:2, 3] for f in S['frames']])
    def near(g):
        P = np.vstack([g[2], g[2].mean(0)[None]]); return float(np.sqrt(((P[:, None, :] - CAM[None, ::5, :]) ** 2).sum(-1)).min())
    keep = [i for i in keep if G[i][1] - G[i][0] >= 3.0 and near(G[i]) <= 35.0]
    objs = [objs[i] for i in keep]; G = [G[i] for i in keep]; n = len(S['frames'])
    stat = dict(cand=len(objs), delete=0, lower=0, hedge=0, untouched=0, few=0, skip_tilt=0); log = []
    def finish():
        print(key, stat)
        if logp: json.dump(dict(key=key, stat=stat, log=log), open(logp + '.new', 'w'), ensure_ascii=False, indent=1); os.replace(logp + '.new', logp)
        if not dry:
            os.makedirs(os.path.dirname(os.path.abspath(sout)), exist_ok=True)
            json.dump(S, open(sout + '.new', 'w'), allow_nan='NaN' in open(sin).read()); os.replace(sout + '.new', sout)
    segs = sorted(glob.glob(st + '/labels/seg/*.png'))
    if not objs or not segs: stat['skip'] = 'noobj_or_noseg'; return finish()
    br = []
    for fp in sorted(glob.glob(st + '/frames_all/*.jpg'))[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    day = bool(br) and float(np.median(br)) >= 70; stat['day'] = day; stat['bright'] = round(float(np.median(br)), 1) if br else None
    Z0 = np.array([g[0] for g in G]); HS = np.zeros((len(objs), NB, 4), np.int64); LS = np.zeros((len(objs), 2), np.int64)
    W, H = 512, 288
    for g in range(0, n, 4):
        sp = f'{st}/labels/seg/{g:05d}.png'
        if not os.path.exists(sp): continue
        ID, DZ, RX, RY, c2w = zbuf(S, g, objs, W, H); mo = (ID >= 0) & (DZ <= 45.0)
        if not mo.any(): continue
        sg = cv2.resize(cv2.imread(sp, -1), (W, H), interpolation=cv2.INTER_NEAREST); q0 = DZ[mo]; ii = ID[mo]
        dp = f'{st}/labels/depth/{g:05d}.png'; kp = np.ones(len(q0), bool)
        if os.path.exists(dp):
            fd = cv2.imread(dp, -1).astype(np.float32) / 1000.0
            if fd.shape != (H, W): fd = cv2.resize(fd, (W, H), interpolation=cv2.INTER_NEAREST)
            f0 = fd[mo]; kp = ~((f0 > 0.3) & (f0 < q0 - (0.10 * q0 + 1.0))); beyond = (f0 > 1.15 * q0 + 2.0)
        else: beyond = np.zeros(len(q0), bool)
        wz = (c2w[2, 0] * RX[mo] + c2w[2, 1] * RY[mo] + c2w[2, 2]) * q0 + c2w[2, 3]
        hb = np.clip(((wz - Z0[ii]) / 0.5).astype(int), 0, NB - 1)
        gg = GRP[sg[mo]]
        # 0 S same-depth building/wall/fence  1 T sky or photo clearly farther (see-through)  2 V same-depth vegetation  3 O same-depth other
        cl = np.where((gg == 3) | beyond, 1, np.where(gg <= 1, 0, np.where(gg == 2, 2, 3)))
        np.add.at(HS, (ii[kp], hb[kp], cl[kp]), 1)
        lp = f'{st}/sensor_depth/{g:05d}.png'
        if os.path.exists(lp):
            d = cv2.imread(lp, -1).astype(np.float32) / 1000.0
            if d.shape != (H, W): d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
            d0 = d[mo]; m = (d0 > 0.5) & (d0 < 64); tol = 0.10 * q0 + 1.0
            np.add.at(LS[:, 0], ii[m & (np.abs(d0 - q0) < tol)], 1); np.add.at(LS[:, 1], ii[m & (d0 > 1.15 * q0 + 2.0)], 1)
    LP = None; LT = None
    def lidar_floor(g):
        nonlocal LP, LT
        if LP is None:
            ds = np.load(st + '/points_static_sem.npz'); m_ = np.isin(ds['sem'], (2, 3, 4))    # v3: only accept pseudo-semantics = building/wall/fence points; tree crowns do not count
            LP = ds['xyz'][m_].astype(np.float32)
            if not len(LP): LP = np.zeros((1, 3), np.float32) + 1e6
            LT = cKDTree(LP[:, :2])
        z0, z1, XY, smin, smax = g; hull = cv2.convexHull(XY.astype(np.float32)).reshape(-1, 2); c = hull.mean(0); r = float(np.linalg.norm(hull - c, axis=1).max()) + 1.0
        idx = LT.query_ball_point(c, r)
        if not idx: return None
        Pn = LP[idx]; dd = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), True) for x, y in Pn[:, :2]]) if len(Pn) < 60000 else None
        if dd is None: return z1    # building with too many points: do not lower
        Pn = Pn[(dd > -1.0) & (Pn[:, 2] > z0 + 0.3) & (Pn[:, 2] < z1 + 0.5)]
        return float(np.percentile(Pn[:, 2], 95)) + 0.3 if len(Pn) >= 20 else None
    dele = set()
    for oi, o in enumerate(objs):
        z0, z1, XY, smin, smax = G[oi]; h = HS[oi]; tot = int(h.sum()); sup, thru = int(LS[oi, 0]), int(LS[oi, 1])
        cat = str(o['category']).lower(); wallish = cat in ('wall', 'fence') or smin <= 1.0
        rec = dict(id=o['id'], cat=cat, h=round(z1 - z0, 1), smin=round(smin, 1), smax=round(smax, 1), tot=tot, sup=sup, thru=thru)
        act = None; newtop = None
        if tot >= 400:
            sh = h.sum(0) / tot; bw = sh[0]; rec['share'] = [round(float(x), 2) for x in sh]
            if day and sh[1] >= 0.85 and bw < 0.08 and sup < max(50, 0.2 * thru): act = 'D1'
            elif day and thru >= 300 and thru >= 5 * sup and bw < 0.30: act = 'D2'
            elif (not day) and thru >= 500 and thru >= 8 * sup: act = 'D2n'
            elif day and sh[2] >= 0.85 and bw < 0.05:
                if smin <= 3.0: act = 'C'
                elif sup < 200 and lidar_floor(G[oi]) is None: act = 'D3'
            elif day:
                top = int(np.ceil((z1 - z0) / 0.5)); b = min(top, NB) - 1; cut = b + 1
                while b >= 0:
                    t = int(h[b].sum())
                    if t < 30: break
                    s = h[b] / t
                    if (s[1] + s[2] >= 0.75 and s[0] < 0.20) if wallish else (s[1] >= 0.70 and s[0] < 0.12): cut = b; b -= 1
                    else: break
                nt = z0 + cut * 0.5; rec['cut_photo'] = round(nt - z0, 1); rec['stop_bin'] = None if b < 0 else [int(x) for x in h[b]]
                if nt < z1 - 0.01:
                    lf = None if wallish else lidar_floor(G[oi]); hmin = 0.8 if wallish else 2.5   # v4: wall/fence does not use LiDAR floor (raised by tree crowns behind the wall)
                    nt = max(nt, z0 + min(hmin, z1 - z0), lf if lf is not None else -1e9); rec['lidar_floor'] = None if lf is None else round(lf - z0, 1)
                    if z1 - nt >= 1.0 and (z1 - nt) >= (0.15 if wallish else 0.30) * (z1 - z0) and (wallish or bw < 0.30): act = 'A'; newtop = nt
        elif thru >= (300 if day else 500) and thru >= (5 if day else 8) * max(sup, 1) and tot >= 100: act = 'D2' if day else 'D2n'
        else: stat['few'] += 1
        if act == 'C':
            lf = lidar_floor(G[oi]); newtop = min(z1, z0 + 2.5, max(lf if lf is not None else z0 + 1.2, z0 + 1.2))
        if act in ('A', 'C') and not o.get('poly'):
            if any((not upright(p)) and part_corners(p)[:, 2].max() > newtop + 0.05 for p in o['parts'] if p.get('center') is not None and p.get('size') is not None):
                stat['skip_tilt'] += 1; rec['act'] = 'skip_tilt'; log.append(rec); continue
        if act is None:
            stat['untouched'] += 1
            if tot >= 3000: rec['act'] = 'none'; log.append(rec)
            continue
        rec['act'] = act
        pv = o.get('provenance'); pv = dict(pv) if isinstance(pv, dict) else ({'src': pv} if pv is not None else {})
        if act.startswith('D'):
            dele.add(id(o)); stat['delete'] += 1; log.append(rec); continue
        rec['newh'] = round(newtop - z0, 1)
        if o.get('poly'): o['height'] = float(newtop - z0)
        else:
            for fld in ('parts', 'boxes'):
                out = []
                for p in o.get(fld) or []:
                    if p.get('center') is None or p.get('size') is None or not upright(p): out.append(p); continue
                    c = list(p['center']); s = list(p['size']); zb, zt = c[2] - s[2] / 2, c[2] + s[2] / 2
                    if zt > newtop:
                        if newtop - zb < 0.3:
                            if fld == 'parts': continue
                            zt = zb + 0.3
                        else: zt = newtop
                        c[2] = (zb + zt) / 2; s[2] = zt - zb; p = dict(p); p['center'] = c; p['size'] = s
                    out.append(p)
                if fld in o: o[fld] = out
            if not o.get('parts'): dele.add(id(o)); stat['delete'] += 1; rec['act'] += '->empty'; log.append(rec); continue
        if act == 'C':
            o['category'] = 'hedge'; stat['hedge'] += 1
            for p in o.get('parts') or []: p['rgb'] = [0.34496, 0.5162, 0.29372]
        else: stat['lower'] += 1
        pv['pwall_v41'] = dict(act=act, old_h=round(z1 - z0, 2), new_h=round(newtop - z0, 2), share=rec.get('share'), lidar=[sup, thru]); o['provenance'] = pv
        log.append(rec)
    if dele: S['objects'] = [o for o in S['objects'] if id(o) not in dele]
    finish()
if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; lg = sys.argv[sys.argv.index('--log') + 1] if '--log' in sys.argv else None
    if lg in a: a.remove(lg)
    main(a[0], a[1], a[2], dry='--dry' in sys.argv, logp=lg)
