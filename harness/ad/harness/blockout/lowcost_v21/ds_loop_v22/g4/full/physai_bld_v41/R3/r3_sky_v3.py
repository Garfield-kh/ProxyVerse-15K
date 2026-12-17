#!/usr/bin/env python3
"""r3_sky.py SCENE_IN SCENE_OUT KEY [--log LOG.json] (physai big grey wall, round 3, class C: LiDAR does not reach the upper part of near buildings)
On the per-section layer-wise top-cut framework of bld_layer_v13.py, with photo evidence instead: all frames, pixels where this object is the nearest surface (z-buffered with all non-ground objects),
per 0.5 m layer and per 6 m section of long buildings count photo building-wall / vegetation / sky; from the top down, layers with sky >= 45% and >= 0.8x building-wall are cut, stopping at the first layer dominated by photo building-wall.
Only buildings/houses (no walls, thin panels), height >= 4 m, new top >= 3 m, only buildings <= 14 m tall, cut >= 1.5 m, cut >= 1 m and >= 10%; daytime only. Roof objects on top move down with it (as in v13)."""
import json, os, sys, glob, numpy as np, cv2
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_bld_v41')); import bld_carve_v3 as BC
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_wall_v40')
sys.path.insert(0, D); import pwall_fix_final as PW
HB = 0.5; NB = 120
R = float(os.environ.get('BL_R', 2.0)); SL = float(os.environ.get('BL_SL', 6.0)); DEEP = float(os.environ.get('BL_DEEP', 8.0)); NS = 40; MINOBS = int(os.environ.get('BL_MINOBS', 150)); SKYF = float(os.environ.get('SK_F', 0.45)); SKYB = float(os.environ.get('SK_B', 0.8)); HMAX = float(os.environ.get('SK_HMAX', 14.0)); MINCUT = float(os.environ.get('SK_MINCUT', 1.5)); FSTEP = int(os.environ.get('BL_FSTEP', 2))
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    S = json.load(open(sin)); st = f'{PW.ST}/{key}/materials'
    objs = [o for o in S['objects'] if str(o.get('category')).lower() in ('building', 'house') and (o.get('poly') or o.get('parts'))]
    G = [PW.geom(o) for o in objs]
    CAM = np.array([np.asarray(f['c2w'], float)[:2, 3] for f in S['frames']])
    def near(g):
        P = np.vstack([g[2], g[2].mean(0)[None]]); return float(np.sqrt(((P[:, None, :] - CAM[None, ::5, :]) ** 2).sum(-1)).min())
    keep = [i for i, g in enumerate(G) if g is not None and 4.0 <= g[1] - g[0] <= HMAX and g[3] > 1.0 and near(g) <= 40.0]   # v2: cutting a few metres off tall buildings is invisible and caused many gold false hits -> only <= HMAX
    objs = [objs[i] for i in keep]; G = [G[i] for i in keep]
    stat = dict(cand=len(objs), lower=0, untouched=0, skip_tilt=0); log = []
    def finish():
        print(key, stat)
        if logp: json.dump(dict(key=key, stat=stat, log=log), open(logp + '.new', 'w'), ensure_ascii=False, indent=1); os.replace(logp + '.new', logp)
        os.makedirs(os.path.dirname(os.path.abspath(sout)), exist_ok=True)
        json.dump(S, open(sout + '.new', 'w'), allow_nan='NaN' in open(sin).read()); os.replace(sout + '.new', sout)
    br = []
    for fp in sorted(glob.glob(st + '/frames_all/*.jpg'))[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    day = bool(br) and float(np.median(br)) >= 70; stat['day'] = day
    if not objs or not day: stat['skip'] = 'noobj' if not objs else 'night'; return finish()
    W, H = 512, 288; lps = sorted(glob.glob(st + '/sensor_depth/*.png'))
    toprow = np.full(W, H)
    for lp in lps[::10]:
        d = cv2.imread(lp, -1)
        if d.shape != (H, W): d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
        v = d > 0; toprow = np.minimum(toprow, np.where(v.any(0), np.argmax(v, 0), H))
    toprow = cv2.erode(toprow[None].astype(np.float32), np.ones((1, 9))).ravel()
    infov = np.arange(H)[:, None] >= toprow[None, :] + 2
    Z0 = np.array([g[0] for g in G]); C = np.zeros((len(objs), NS, NB, 3), np.int64)
    AX = []
    for g in G:
        r = cv2.minAreaRect(g[2].astype(np.float32)); a = np.deg2rad(r[2]); ax = np.array([np.cos(a), np.sin(a)]) if r[1][0] >= r[1][1] else np.array([-np.sin(a), np.cos(a)])
        t = g[2] @ ax; AX.append((ax, float(t.min()), float(t.max()), g[4] >= 15.0))
    GR = [BC.Grid(o, g) for o, g in zip(objs, G)]
    for gr in GR: gr.free = None; gr.inside = cv2.dilate(gr.inside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0   # footprint dilated by 1 cell
    # r3_sky: photo evidence (every FSTEP frames, not limited to the LiDAR field of view). Pixels where this object is the nearest surface (z-buffered with all non-ground objects, occluded ones not counted):
    # 0=photo building/wall/fence 1=vegetation 2=sky. Much sky in the top layers -> model taller than the real building (LiDAR does not reach the upper part of near buildings; only photos help).
    FLAT = ('terrain', 'road', 'ground', 'sidewalk', 'marking', 'curb', 'crosswalk', 'lane', 'parking', 'grass')
    allo = [o for o in S['objects'] if (o.get('poly') or o.get('parts')) and str(o.get('category')).lower() not in FLAT]
    pos = {id(o): k for k, o in enumerate(allo)}; amap = np.full(len(allo) + 1, -1)
    for oi, o in enumerate(objs): amap[pos[id(o)]] = oi
    AXv = np.array([a[0] for a in AX]); T0 = np.array([a[1] for a in AX]); LONG = np.array([a[3] for a in AX])
    for g in range(0, len(S['frames']), FSTEP):
        sp = f'{st}/labels/seg/{g:05d}.png'
        if not os.path.exists(sp): continue
        ID, DZ, RX, RY, c2w = PW.zbuf(S, g, allo, W, H)
        ii = amap[np.where(ID >= 0, ID, len(allo))]; mo = (ii >= 0) & (DZ < 60)
        if not mo.any(): continue
        sg = cv2.resize(cv2.imread(sp, -1), (W, H), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(mo); q = DZ[ys, xs]; ii = ii[ys, xs]; s = sg[ys, xs]
        Rw = c2w[:3, :3]; t0 = c2w[:3, 3]; dirs = np.c_[RX[ys, xs], RY[ys, xs], np.ones(len(q))] @ Rw.T
        wz = t0[2] + dirs[:, 2] * q
        hb = np.clip(((wz - Z0[ii]) / HB).astype(int), 0, NB - 1)
        cl = np.full(len(q), -1); cl[np.isin(s, (2, 3, 4))] = 0; cl[s == 8] = 1; cl[s == 10] = 2
        Pw = t0[None, :2] + dirs[:, :2] * q[:, None]
        tt = (Pw * AXv[ii]).sum(1) - T0[ii]; sec = np.where(LONG[ii], np.clip((tt / SL).astype(int), 0, NS - 1), 0)
        m = cl >= 0; np.add.at(C, (ii[m], sec[m], hb[m], cl[m]), 1)
    def decide(Cs, z0, z1, wallish):
        """From the top down: layer pixels < MINOBS -> unknown, continue; sky >= SKYF*layer and sky >= SKYB*building-wall -> cut; otherwise stop (stop layer needs building-wall >= 50). After cutting starts, stop after 4 consecutive unknown layers."""
        top = min(int(np.ceil((z1 - z0) / HB)), NB) - 1; b = top; started = False; gap = 0; cut = top + 1; stopB = 0
        while b >= 0:
            Bc, Vc, Fc = (int(x) for x in Cs[b]); tot = Bc + Vc + Fc
            if tot < MINOBS:
                if started:
                    gap += 1
                    if gap >= 4: break
                b -= 1; continue
            if Fc >= SKYF * tot and Fc >= SKYB * Bc: started = True; gap = 0; cut = b; b -= 1; continue
            stopB = Bc; break
        nt = max(z0 + cut * HB, z0 + min(3.0, z1 - z0))   # v3: minimum 3 m (snowy roofs are segmented as sky; gold n06e58e3a bungalow 4.5->2.5)
        if stopB < 50 or not (z1 - nt >= MINCUT and z1 - nt >= 0.10 * (z1 - z0)): return None, stopB
        return nt, stopB
    from shapely.geometry import Polygon, Point, box as sbox
    from shapely import affinity
    from shapely.ops import unary_union
    add = []; rm = set(); moved = set()
    for oi, o in enumerate(objs):
        z0, z1, XY, smin, smax = G[oi]; cat = str(o['category']).lower(); wallish = cat == 'wall' or smin <= 1.0
        ax, tmin, tmax, long_ = AX[oi]; nsec = min(NS, int(np.ceil((tmax - tmin) / SL)) + 1) if long_ else 1
        dec = [decide(C[oi, j], z0, z1, wallish) for j in range(nsec)]
        nts = [d[0] for d in dec]
        if nsec >= 3:   # v7: an isolated section in a long object does not count (a real "drawn too tall / merged" case spans at least two consecutive sections), unless more than half is cut
            nts = [x if x is None or (j > 0 and nts[j - 1] is not None) or (j < nsec - 1 and nts[j + 1] is not None) or ((x - z0) <= 0.5 * (z1 - z0) and z1 - z0 < 10.0) else None for j, x in enumerate(nts)]
        if nsec >= 3:   # v11: an evidence-less section between two cut sections follows the higher of its neighbours (avoids a lone tall panel after cutting)
            dd = [d[1] for d in dec]
            nts = [x if x is not None or not (0 < j < nsec - 1 and nts[j - 1] is not None and nts[j + 1] is not None and dd[j] < 50) else max(nts[j - 1], nts[j + 1]) for j, x in enumerate(nts)]
        rec = dict(id=o['id'], cat=cat, h=round(z1 - z0, 1), smin=round(smin, 1), smax=round(smax, 1), nsec=nsec, newh=[None if x is None else round(x - z0, 1) for x in nts], obs=int(C[oi].sum()))
        if all(x is None for x in nts):
            stat['untouched'] += 1; rec['act'] = 'none'
            if C[oi].sum() >= 500: log.append(rec)
            continue
        # v13: things on top of this building (roof objects etc., no trees) move down to the new top so they do not float
        fpp = Polygon(cv2.convexHull(XY.astype(np.float32)).reshape(-1, 2)).buffer(0.5); ntmin = min(x for x in nts if x is not None)
        for o3 in S['objects']:
            if o3 is o or id(o3) in moved: continue
            c3n = str(o3.get('category')).lower()
            if c3n in ('terrain', 'road', 'ground', 'sidewalk', 'marking', 'curb', 'crosswalk', 'lane', 'tree', 'shrub', 'hedge', 'vegetation', 'palm', 'bush'): continue
            g3 = PW.geom(o3) if (o3.get('poly') or o3.get('parts')) else None
            if g3 is None: continue
            c3 = g3[2].mean(0)
            if not (g3[0] > ntmin + 0.3 and g3[0] < z1 + 1.0 and fpp.contains(Point(float(c3[0]), float(c3[1])))): continue
            j = int(np.clip((float(c3 @ ax) - tmin) / SL, 0, nsec - 1)) if nsec > 1 else 0
            if nts[j] is None: continue
            dz = float(nts[j] - min(z1, g3[0]))
            if o3.get('poly'): o3['poly'] = [[p[0], p[1], p[2] + dz] if len(p) > 2 else p for p in o3['poly']]
            for fld in ('parts', 'boxes'):
                if o3.get(fld): o3[fld] = [dict(p, center=[p['center'][0], p['center'][1], p['center'][2] + dz]) if p.get('center') is not None else p for p in o3[fld]]
            moved.add(id(o3)); rec.setdefault('moved', []).append([o3['id'], round(dz, 1)])
        # units: one per poly; one per upright part for parts objects
        units = []
        if o.get('poly'):
            P = np.asarray(o['poly'], float); units.append((Polygon(P[:, :2]).buffer(0), z0, z0 + float(o.get('height') or 0), None))
        else:
            ps = [p for p in o.get('parts') or [] if p.get('center') is not None and p.get('size') is not None]
            if any(not PW.upright(p) for p in ps): stat['skip_tilt'] += 1; rec['act'] = 'skip_tilt'; log.append(rec); continue
            for p in ps:
                Cc = PW.part_corners(p); hull = cv2.convexHull(Cc[:, :2].astype(np.float32)).reshape(-1, 2)
                units.append((Polygon(hull).buffer(0), float(Cc[:, 2].min()), float(Cc[:, 2].max()), p.get('rgb')))
        n = np.array([ax[1] * -1, ax[0]]); BIG = 1e4
        pieces = []
        for (fp, ub, ut, rgb) in units:
            if fp.is_empty: continue
            cur = None
            for j in range(nsec):
                lo = tmin + j * SL if nsec > 1 else -BIG; hi = (tmin + (j + 1) * SL if j < nsec - 1 else BIG) if nsec > 1 else BIG
                c = [ax * lo + n * BIG, ax * hi + n * BIG, ax * hi - n * BIG, ax * lo - n * BIG]
                g = fp.intersection(Polygon(c))
                if g.is_empty or g.area < 0.3: continue
                top = ut if nts[j] is None else min(ut, nts[j])
                if top - ub < 0.3: continue
                if cur is not None and abs(cur[1] - top) < 1.0: cur = (unary_union([cur[0], g]), max(cur[1], top)); continue
                if cur is not None: pieces.append((cur[0], ub, cur[1], rgb))
                cur = (g, top)
            if cur is not None: pieces.append((cur[0], ub, cur[1], rgb))
        pv = o.get('provenance'); pv = dict(pv) if isinstance(pv, dict) else ({'src': pv} if pv is not None else {})
        pv['r3sky_v41'] = dict(old_h=round(z1 - z0, 2), new_h=rec['newh'], note='photos per layer (segments, all frames, occluded ones not counted): the top layers of photos are sky -> carve down to the first layer of photo building wall')
        k = 0
        for (g, ub, top, rgb) in pieces:
            gs = [g] if g.geom_type == 'Polygon' else [x for x in getattr(g, 'geoms', []) if x.geom_type == 'Polygon']
            for gg in gs:
                gg = gg.simplify(0.2)
                if gg.is_empty or gg.area < 1.0: continue
                xy = np.asarray(gg.exterior.coords)[:-1]
                o2 = {kk: vv for kk, vv in o.items() if kk not in ('poly', 'height', 'parts', 'boxes', 'thickness', 'id')}
                o2['id'] = f"{o['id']}__k{k}"; k += 1
                o2['poly'] = [[float(x), float(y), float(ub)] for x, y in xy]; o2['height'] = float(top - ub); o2['provenance'] = pv
                if rgb is not None: o2['rgb'] = rgb
                add.append(o2)
        rm.add(id(o)); stat['lower'] += 1; rec['act'] = 'lower'; rec['npieces'] = k; log.append(rec)
    if rm: S['objects'] = [o for o in S['objects'] if id(o) not in rm] + add
    finish()
if __name__ == '__main__':
    a = sys.argv[1:]; lg = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; del a[i:i + 2]
    main(a[0], a[1], a[2], logp=lg)
