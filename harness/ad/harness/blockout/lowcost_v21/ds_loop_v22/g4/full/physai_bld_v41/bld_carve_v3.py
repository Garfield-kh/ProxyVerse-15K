#!/usr/bin/env python3
"""bld_carve.py SCENE_IN SCENE_OUT KEY [--log LOG.json] [--only id1,id2]
(physai big grey wall, round 2: rebuild buildings/walls by "carving" with real LiDAR. No large model is called. Only removes, never adds.)
Idea: building/wall objects become 0.5 m grid columns (each cell has bottom z0, top top). Per frame (every 2nd) the object is rendered as per-pixel depth q (z-buffer) and compared with real LiDAR sensor_depth d:
  - LiDAR hits the face (|d-q|<tol): the cell has "something" at that height (support); the column top cannot be below it;
  - LiDAR passes through and hits behind (d > q+max(1.5, 0.08q)): the cells the ray crosses from q to d-margin are empty at that height;
  - no return inside the LiDAR field of view and photo segmentation = sky: the cells the ray crosses from q to 25 m inward are empty at that height (glass / black surfaces do not count, only sky).
Per cell: the lowest layer with empty votes >= NV -> new top = that layer's bottom - 0.0, but not below the highest supported point + 0.2; new top < bottom + minimum height -> the cell is deleted.
Changed only if the carved volume of the object is >= MINFRAC; then the remaining cells are rebuilt as upright boxes (connected components -> split in half along the long side if the fill ratio is low, split into two height layers if the height difference is large).
Placed too near (front few metres crossed by rays) -> front carved away; several buildings merged into one -> gaps between them crossed by rays -> split; low wall drawn too tall -> rays pass / sky seen above the wall top -> lowered to the measured height.
Cells without enough evidence stay unchanged. Writes .new then mv; provenance adds bldcarve_v41."""
import json, os, sys, glob, numpy as np, cv2
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_wall_v40')
sys.path.insert(0, D); import pwall_fix_final as PW
ST = PW.ST; CATS = PW.CATS
CS = 0.5; HB = 0.5; NHB = 100
NV = int(os.environ.get('BC_NV', 5)); MINFRAC = float(os.environ.get('BC_MINFRAC', 0.25)); SKYR = float(os.environ.get('BC_SKYR', 25.0))
QMAX = float(os.environ.get('BC_QMAX', 60.0)); FSTEP = int(os.environ.get('BC_FSTEP', 2)); PSTEP = int(os.environ.get('BC_PSTEP', 2))
USE_SKY = int(os.environ.get('BC_SKY', 1))

def rot2(p):
    R = np.asarray(p.get('R') or np.eye(3), float); return R

class Grid:
    def __init__(s, o, g):
        z0, z1, XY, smin, smax = g
        s.z0 = z0; lo = XY.min(0) - 1.0; hi = XY.max(0) + 1.0
        s.lo = lo; s.nx = int(np.ceil((hi[0] - lo[0]) / CS)); s.ny = int(np.ceil((hi[1] - lo[1]) / CS))
        s.top = np.full((s.ny, s.nx), -np.inf, np.float32)
        def pix(P): return np.round((P[:, :2] - lo) / CS * 8).astype(np.int32)
        if o.get('poly'):
            P = np.asarray(o['poly'], float); m = np.zeros((s.ny, s.nx), np.uint8); cv2.fillPoly(m, [pix(P)], 1, shift=3)
            s.top[m > 0] = z0 + float(o.get('height') or 0)
        else:
            for p in o.get('parts') or []:
                if p.get('center') is None or p.get('size') is None: continue
                C = PW.part_corners(p); hull = cv2.convexHull(C[:, :2].astype(np.float32)).reshape(-1, 2)
                m = np.zeros((s.ny, s.nx), np.uint8); cv2.fillPoly(m, [pix(hull)], 1, shift=3)
                s.top[m > 0] = np.maximum(s.top[m > 0], float(C[:, 2].max()))
        s.inside = np.isfinite(s.top)
        s.free = np.zeros((s.ny, s.nx, NHB), np.int32); s.sup = np.full((s.ny, s.nx), -np.inf, np.float32); s.nsup = np.zeros((s.ny, s.nx), np.int32)
    def idx(s, P):
        ix = np.floor((P[:, 0] - s.lo[0]) / CS).astype(int); iy = np.floor((P[:, 1] - s.lo[1]) / CS).astype(int)
        ok = (ix >= 0) & (iy >= 0) & (ix < s.nx) & (iy < s.ny)
        ix = np.where(ok, ix, 0); iy = np.where(ok, iy, 0); ok &= s.inside[iy, ix]
        return ix, iy, ok
    def add_free(s, P):
        ix, iy, ok = s.idx(P); h = P[:, 2] - s.z0; ok &= (h > 0.3) & (h < s.top[iy, ix] - s.z0)
        b = np.clip((h / HB).astype(int), 0, NHB - 1); np.add.at(s.free, (iy[ok], ix[ok], b[ok]), 1)
    def add_sup(s, P):
        ix, iy, ok = s.idx(P); h = P[:, 2]; ok &= (h > s.z0 + 0.3)
        np.maximum.at(s.sup, (iy[ok], ix[ok]), h[ok]); np.add.at(s.nsup, (iy[ok], ix[ok]), 1)
    def carve(s, hmin):
        nt = s.top.copy(); cum = s.free >= NV
        anyf = cum.any(2); first = np.argmax(cum, axis=2)
        cand = s.z0 + first * HB
        sup = np.where(s.nsup >= 2, s.sup + 0.2, -np.inf)
        cand = np.maximum(cand, sup)
        # v3: carve only interior cells >= 1 cell from the footprint edge (0.5 m edge cells get wrongly carved by grazing rays); the edge ring follows the adjacent interior cell
        inner = cv2.erode(s.inside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        m = inner & anyf & (cand < s.top - 0.4)
        nt[m] = cand[m]
        ring = s.inside & ~inner
        if ring.any() and inner.any():
            ntin = np.where(inner, nt, -np.inf).astype(np.float32); mx = cv2.dilate(ntin, np.ones((3, 3), np.uint8))
            topin = np.where(inner, s.top, -np.inf).astype(np.float32); mt = cv2.dilate(topin, np.ones((3, 3), np.uint8))
            r2 = ring & np.isfinite(mx) & (mx < mt - 0.4)
            nt[r2] = np.minimum(nt[r2], mx[r2]); m = m | r2
        keep = s.inside & (nt >= s.z0 + hmin)
        return nt, keep, m

def decompose(cells, tops, z0, depth=0, out=None):
    """cells: Nx2 world-frame cell centres; tops: N. Returns [(rect, top)]"""
    if out is None: out = []
    if len(cells) < 8: return out
    if depth < 2 and tops.max() - tops.min() > 2.5:
        thr = (np.percentile(tops, 20) + np.percentile(tops, 80)) / 2
        a = tops < thr
        if a.sum() >= 8 and (~a).sum() >= 8 and abs(np.median(tops[a]) - np.median(tops[~a])) > 2.0:
            decompose(cells[a], tops[a], z0, depth + 1, out); decompose(cells[~a], tops[~a], z0, depth + 1, out); return out
    # connected components
    lo = cells.min(0); ij = np.round((cells - lo) / CS).astype(int); m = np.zeros((ij[:, 1].max() + 1, ij[:, 0].max() + 1), np.uint8); m[ij[:, 1], ij[:, 0]] = 1
    n, lab = cv2.connectedComponents(m, connectivity=8)
    if n > 2:
        L = lab[ij[:, 1], ij[:, 0]]
        for c in range(1, n): sel = L == c; decompose(cells[sel], tops[sel], z0, depth, out)
        return out
    pts = np.vstack([cells + [dx, dy] for dx in (-CS / 2, CS / 2) for dy in (-CS / 2, CS / 2)]).astype(np.float32)
    r = cv2.minAreaRect(pts); area = r[1][0] * r[1][1]; fill = len(cells) * CS * CS / max(area, 1e-6)
    if fill < 0.60 and depth < 5 and len(cells) >= 24:
        ang = np.deg2rad(r[2]); ax = np.array([np.cos(ang), np.sin(ang)]) if r[1][0] >= r[1][1] else np.array([-np.sin(ang), np.cos(ang)])
        t = (cells - np.asarray(r[0])) @ ax; a = t < np.median(t)
        decompose(cells[a], tops[a], z0, depth + 1, out); decompose(cells[~a], tops[~a], z0, depth + 1, out); return out
    if len(cells) * CS * CS < 4.0: return out
    out.append((r, float(np.percentile(tops, 60)))); return out

def boxes_from(rects, z0, rgb=None, role='body'):
    P = []
    for (c, (w, l), ang), top in rects:
        h = top - z0
        if h < 0.5: continue
        a = np.deg2rad(ang); R = [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
        p = dict(shape='box', center=[float(c[0]), float(c[1]), float(z0 + h / 2)], size=[float(w), float(l), float(h)], R=R, role=role)
        if rgb is not None: p['rgb'] = rgb
        P.append(p)
    return P

def main(sin, sout, key, logp=None, only=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    S = json.load(open(sin)); st = f'{ST}/{key}/materials'
    objs = [o for o in S['objects'] if str(o.get('category')).lower() in CATS and (o.get('poly') or o.get('parts'))]
    if only: objs = [o for o in objs if o['id'] in only]
    G = [PW.geom(o) for o in objs]
    CAM = np.array([np.asarray(f['c2w'], float)[:2, 3] for f in S['frames']])
    def near(g):
        P = np.vstack([g[2], g[2].mean(0)[None]]); return float(np.sqrt(((P[:, None, :] - CAM[None, ::5, :]) ** 2).sum(-1)).min())
    keep = [i for i, g in enumerate(G) if g is not None and g[1] - g[0] >= 2.0 and near(g) <= 40.0]
    objs = [objs[i] for i in keep]; G = [G[i] for i in keep]
    stat = dict(cand=len(objs), carved=0, removed=0, untouched=0); log = []
    def finish():
        print(key, stat)
        if logp: json.dump(dict(key=key, stat=stat, log=log), open(logp + '.new', 'w'), ensure_ascii=False, indent=1); os.replace(logp + '.new', logp)
        os.makedirs(os.path.dirname(os.path.abspath(sout)), exist_ok=True)
        json.dump(S, open(sout + '.new', 'w'), allow_nan='NaN' in open(sin).read()); os.replace(sout + '.new', sout)
    if not objs: stat['skip'] = 'noobj'; return finish()
    GR = [Grid(o, g) for o, g in zip(objs, G)]
    # upper edge of the LiDAR field of view (highest valid row per column, minimum row over all frames)
    lps = sorted(glob.glob(st + '/sensor_depth/*.png')); W, H = 512, 288
    toprow = np.full(W, H, np.int32)
    for lp in lps[::10]:
        d = cv2.imread(lp, -1)
        if d is None: continue
        if d.shape != (H, W): d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
        v = d > 0; r = np.where(v.any(0), np.argmax(v, 0), H); toprow = np.minimum(toprow, r)
    toprow = cv2.erode(toprow[None].astype(np.float32), np.ones((1, 9))).ravel() + 2   # margin
    rows = np.arange(H)[:, None]
    nsamp = 0
    for lp in lps[::FSTEP]:
        g = int(os.path.basename(lp)[:-4])
        if g >= len(S['frames']): continue
        sp = f'{st}/labels/seg/{g:05d}.png'
        d = cv2.imread(lp, -1).astype(np.float32) / 1000.0
        if d.shape != (H, W): d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
        ID, DZ, RX, RY, c2w = PW.zbuf(S, g, objs, W, H)
        mo = (ID >= 0) & (DZ <= QMAX)
        if PSTEP > 1:
            sub = np.zeros_like(mo); sub[::PSTEP, ::PSTEP] = True; mo &= sub
        if not mo.any(): continue
        valid = d > 0.5
        # no return: inside the field of view, no return within +-4 rows and +-1 column
        nr = cv2.dilate(valid.astype(np.uint8), np.ones((9, 3), np.uint8)) == 0
        infov = rows >= toprow[None, :]
        sky = np.zeros((H, W), bool)
        if USE_SKY and os.path.exists(sp):
            sg = cv2.resize(cv2.imread(sp, -1), (W, H), interpolation=cv2.INTER_NEAREST); sky = sg == 10
        # pixels with returns use the nearest value within 3x3 (sparse LiDAR)
        dd = np.where(valid, d, 0); dmax = cv2.dilate(dd, np.ones((3, 3), np.uint8)); dmin = -cv2.dilate(np.where(valid, -d, -1e4).astype(np.float32), np.ones((3, 3), np.uint8))
        hasd = cv2.dilate(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ys, xs = np.nonzero(mo); q = DZ[ys, xs]; ii = ID[ys, xs]
        rx = RX[ys, xs]; ry = RY[ys, xs]; Rw = c2w[:3, :3]; t0 = c2w[:3, 3]
        dirs = np.c_[rx, ry, np.ones_like(rx)] @ Rw.T     # world direction at z-depth 1
        tol = 0.08 * q + 0.7
        dlo = dmin[ys, xs]; dhi = dmax[ys, xs]; hv = hasd[ys, xs]
        supm = hv & (np.abs(dlo - q) < tol) | hv & (np.abs(dhi - q) < tol)
        beh = hv & (dlo > q + np.maximum(1.5, 0.08 * q)) & ~supm
        skym = (~hv) & nr[ys, xs] & infov[ys, xs] & sky[ys, xs]
        # support
        for oi in np.unique(ii[supm]):
            m = supm & (ii == oi); GR[oi].add_sup(t0 + dirs[m] * q[m, None])
        # empty: sampling along the ray
        end = np.where(beh, dlo - np.maximum(1.0, 0.05 * dlo), np.where(skym, q + SKYR, 0))
        fm = beh | skym
        for oi in np.unique(ii[fm]):
            m = fm & (ii == oi)
            # v3: for pass-through rays the end point must fall outside the object footprint (inside the footprint it is mostly through a window into the interior, not empty)
            mb = m & beh
            if mb.any():
                Pe = t0 + dirs[mb] * dlo[mb, None]; _, _, inn = GR[oi].idx(Pe)
                mm = np.nonzero(mb)[0]; m[mm[inn]] = False
            if not m.any(): continue
            qa = q[m]; ea = end[m]; da = dirs[m]
            L = int(np.ceil((ea - qa).max() / 0.3)) + 2
            ts = qa[:, None] - 0.05 + 0.3 * np.arange(L)[None, :]
            ok = ts < ea[:, None]
            P = t0[None, None, :] + da[:, None, :] * ts[:, :, None]
            P = P[ok]; nsamp += len(P); GR[oi].add_free(P)
    stat['nsamp'] = int(nsamp)
    rm = set(); repl = {}
    for oi, (o, gr) in enumerate(zip(objs, GR)):
        cat = str(o['category']).lower(); z0, z1, XY, smin, smax = G[oi]
        wallish = cat in ('wall', 'fence') or smin <= 1.0
        hmin = 0.6 if wallish else 1.5
        nt, keepm, chg = gr.carve(hmin)
        vol0 = float(np.clip(gr.top[gr.inside] - z0, 0, None).sum()); vol1 = float(np.clip(nt[keepm] - z0, 0, None).sum())
        frac = 1 - vol1 / max(vol0, 1e-6)
        obs = int((gr.free.sum(2) > 0)[gr.inside].sum() + 0)
        rec = dict(id=o['id'], cat=cat, h=round(z1 - z0, 1), smin=round(smin, 1), smax=round(smax, 1), cells=int(gr.inside.sum()), obs=obs,
                   chg=int(chg.sum()), kept=int(keepm.sum()), frac=round(frac, 3), nsup=int(gr.nsup.sum()))
        if frac < MINFRAC and not wallish:
            stat['untouched'] += 1; rec['act'] = 'none'
            if frac > 0.03: log.append(rec)
            continue
        if wallish:
            ob = gr.inside & ((gr.free.sum(2) > 0) | (gr.nsup > 0))
            if ob.sum() < 4: stat['untouched'] += 1; rec['act'] = 'none_fewobs'; log.append(rec); continue
            ntw = max(float(np.percentile(nt[ob], 60)), z0 + 0.8)
            if z1 - ntw < 0.8 or (z1 - ntw) < MINFRAC * (z1 - z0) or (nt[ob] < gr.top[ob] - 0.4).mean() < 0.5: stat['untouched'] += 1; rec['act'] = 'none_wall'; rec['ntw'] = round(ntw - z0, 1); log.append(rec); continue
            if not o.get('poly') and any((not PW.upright(p)) and PW.part_corners(p)[:, 2].max() > ntw + 0.05 for p in o['parts'] if p.get('center') is not None and p.get('size') is not None):
                stat['untouched'] += 1; rec['act'] = 'skip_tilt'; log.append(rec); continue
            if o.get('poly'): o['height'] = float(ntw - z0)
            else:
                for fld in ('parts', 'boxes'):
                    out = []
                    for p in o.get(fld) or []:
                        if p.get('center') is None or p.get('size') is None: out.append(p); continue
                        c = list(p['center']); sz = list(p['size']); zb, zt = c[2] - sz[2] / 2, c[2] + sz[2] / 2
                        if zt > ntw:
                            zt = max(ntw, zb + 0.3); c[2] = (zb + zt) / 2; sz[2] = zt - zb; p = dict(p); p['center'] = c; p['size'] = sz
                        out.append(p)
                    if fld in o: o[fld] = out
            pv = o.get('provenance'); pv = dict(pv) if isinstance(pv, dict) else ({'src': pv} if pv is not None else {})
            pv['bldcarve_v41'] = dict(old_h=round(z1 - z0, 2), new_h=round(ntw - z0, 2), mode='wall_lower', note='true LiDAR: rays above the wall top pass through / no echo from the sky -> lower to the measured height')
            o['provenance'] = pv; stat['carved'] += 1; rec['act'] = 'wall_lower'; rec['newh'] = round(ntw - z0, 1); log.append(rec); continue
        iy, ix = np.nonzero(keepm)
        cells = np.c_[gr.lo[0] + (ix + 0.5) * CS, gr.lo[1] + (iy + 0.5) * CS]; tops = nt[iy, ix]
        rects = decompose(cells, tops, z0) if len(cells) else []
        rgb = None
        for p in o.get('parts') or []:
            if p.get('rgb') is not None: rgb = p['rgb']; break
        P = boxes_from(rects, z0, rgb)
        pv = o.get('provenance'); pv = dict(pv) if isinstance(pv, dict) else ({'src': pv} if pv is not None else {})
        pv['bldcarve_v41'] = dict(old_h=round(z1 - z0, 2), frac=round(frac, 3), nbox=len(P), note='carved out by true LiDAR rays (pass through / no sky echo in view), then rebuild upright boxes from the remaining cells')
        if not P:
            rm.add(id(o)); stat['removed'] += 1; rec['act'] = 'remove'; log.append(rec); continue
        o2 = {k: v for k, v in o.items() if k not in ('poly', 'height', 'thickness', 'parts', 'boxes')}
        o2['parts'] = P; o2['boxes'] = [dict(frame=-1, center=p['center'], size=p['size'], R=p['R']) for p in P]; o2['provenance'] = pv
        repl[id(o)] = o2; stat['carved'] += 1; rec['act'] = 'carve'; rec['nbox'] = len(P); rec['newh'] = [round(p['size'][2], 1) for p in P][:8]; log.append(rec)
    S['objects'] = [repl.get(id(o), o) for o in S['objects'] if id(o) not in rm]
    finish()

if __name__ == '__main__':
    a = sys.argv[1:]; lg = None; only = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; del a[i:i + 2]
    if '--only' in a: i = a.index('--only'); only = set(a[i + 1].split(',')); del a[i:i + 2]
    main(a[0], a[1], a[2], logp=lg, only=only)
