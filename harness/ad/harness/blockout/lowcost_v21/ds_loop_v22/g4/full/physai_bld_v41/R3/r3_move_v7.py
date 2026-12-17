#!/usr/bin/env python3
"""r3_move_v7.py SCENE_IN SCENE_OUT KEY [--log LOG.json]
(physai big grey wall, round 3, class A "misplaced": propose and verify. No large model is called.)
Building/wall objects (height >= 2 m, <= 40 m from the trajectory, daytime segments) scored per frame with real LiDAR sensor_depth: sup = LiDAR hits the face, beh = LiDAR passes through the face and hits behind it.
Candidates: beh >= RA*sup and beh >= 4000 (much LiDAR passes through this face).
Proposals for candidates: translate the whole object by d m along the "pass-through direction" (mean horizontal direction of beh rays), or only move the front face back by d m (d=1..25),
rescore each proposal and take the max sup-beh; accepted if new sup >= 1.5*new beh, new sup >= max(3*old sup, 3000), new photo building/wall support >= 50%,
new footprint overlap with other buildings <= 30%.
If the best proposal lands on an existing building (overlap >= 50%) -> it is a duplicate fake building placed in front; delete.
v3: move/shrink only within 6 m, thin walls are not moved; pass-through deletes also need >= 3000 pass-through at 0-2.5 m height with >= 3x support, and the photo at the pass-through spot is not wall/fence.
v4: thin walls (wall class or short side <= 1 m) are not deleted for pass-through, only as duplicates (gold af79b815 yard wall wrongly deleted).
v5: weak candidates (beh >= 0.4*sup) also try move/shrink: accepted if new support >= 1.2*old+2000, new pass-through <= half the old, new sup >= 1.5*new beh; weak candidates are never deleted.
v6: pass-through deletes protect only the wall class (thin building-class facade panels such as the fake facade fac_052 are still deleted).
v7: translation of parts objects keeps the original shape and does no shrink (v6 turned parts into convex hulls and produced bulbous buildings, n5c1b27e8).
If nothing works -> delete (extra fake building) if >= 60% of the pass-through ray end points are already explained by other objects / ground and beh >= 2*sup at 0-2.5 m too; otherwise unchanged.
Writes .new then mv; provenance adds r3move_v41."""
import json, os, sys, glob, numpy as np, cv2
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_wall_v40')
sys.path.insert(0, D); import pwall_fix_final as PW
from shapely.geometry import Polygon, MultiPoint, box as sbox
from shapely import contains_xy
RA = float(os.environ.get('R3_RA', 2.5)); RB = float(os.environ.get('R3_RB', 0.4)); FSTEP = int(os.environ.get('R3_FSTEP', 3)); DELOK = int(os.environ.get('R3_DEL', 1)); MOVEOK = int(os.environ.get('R3_MOVE', 1))
FLAT = ('terrain', 'road', 'ground', 'sidewalk', 'marking', 'curb', 'crosswalk', 'lane', 'parking', 'grass')
DS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 26]; DMAX = float(os.environ.get('R3_DMAX', 6))
def to_poly(o):
    """object -> (shapely footprint, z0, z1)"""
    g = PW.geom(o)
    if g is None: return None
    if o.get('poly'): fp = Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)
    else: fp = MultiPoint([tuple(p) for p in g[2]]).convex_hull
    return fp, g[0], g[1]
def mk(o, fp, z0, z1, idx):
    o2 = {kk: vv for kk, vv in o.items() if kk not in ('poly', 'height', 'parts', 'boxes', 'thickness', 'id')}
    if fp.geom_type != 'Polygon': fp = max(getattr(fp, 'geoms', [fp]), key=lambda x: x.area)
    xy = np.asarray(fp.simplify(0.1).exterior.coords)[:-1]
    o2['id'] = f"{o['id']}__m{idx}"; o2['poly'] = [[float(x), float(y), float(z0)] for x, y in xy]; o2['height'] = float(z1 - z0)
    rgb = None
    for p in o.get('parts') or []:
        if p.get('rgb') is not None: rgb = p['rgb']; break
    if rgb is not None and o2.get('rgb') is None: o2['rgb'] = rgb
    return o2
def mvparts(o, dxy, idx):
    o2 = json.loads(json.dumps(o)); o2['id'] = f"{o['id']}__m{idx}"
    for fld in ('parts', 'boxes'):
        if o2.get(fld): o2[fld] = [dict(p, center=[p['center'][0] + float(dxy[0]), p['center'][1] + float(dxy[1])] + list(p['center'][2:])) if p.get('center') is not None else p for p in o2[fld]]
    return o2
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    S = json.load(open(sin)); st = f'{PW.ST}/{key}/materials'
    allo = [o for o in S['objects'] if (o.get('poly') or o.get('parts')) and str(o.get('category')).lower() not in FLAT]
    cand = [o for o in allo if str(o.get('category')).lower() in ('wall', 'building', 'house')]
    CAM = np.array([np.asarray(f['c2w'], float)[:2, 3] for f in S['frames']])
    def near(g):
        P = np.vstack([g[2], g[2].mean(0)[None]]); return float(np.sqrt(((P[:, None, :] - CAM[None, ::5, :]) ** 2).sum(-1)).min())
    G = [PW.geom(o) for o in cand]
    keep = [i for i, g in enumerate(G) if g is not None and g[1] - g[0] >= 2.0 and near(g) <= 40.0]
    cand = [cand[i] for i in keep]
    PP = [to_poly(o) for o in cand]
    stat = dict(cand=len(cand), move=0, trim=0, remove=0, untouched=0); log = []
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
    if not cand or not day: stat['skip'] = 'noobj' if not cand else 'night'; return finish()
    W, H = 512, 288; lps = sorted(glob.glob(st + '/sensor_depth/*.png'))
    toprow = np.full(W, H)
    for lp in lps[::10]:
        d = cv2.imread(lp, -1)
        if d.shape != (H, W): d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
        v = d > 0; toprow = np.minimum(toprow, np.where(v.any(0), np.argmax(v, 0), H))
    toprow = cv2.erode(toprow[None].astype(np.float32), np.ones((1, 9))).ravel()
    infov = np.arange(H)[:, None] >= toprow[None, :] + 2
    FR = []
    for lp in lps[::FSTEP]:
        g = int(os.path.basename(lp)[:-4]); sp = f'{st}/labels/seg/{g:05d}.png'
        if g >= len(S['frames']) or not os.path.exists(sp): continue
        d = cv2.imread(lp, -1).astype(np.float32) / 1000
        if d.shape != (H, W): d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
        valid = d > 0.5; hasd = cv2.dilate(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        dmin = -cv2.dilate(np.where(valid, -d, -1e4).astype(np.float32), np.ones((3, 3), np.uint8))
        sg = cv2.resize(cv2.imread(sp, -1), (W, H), interpolation=cv2.INTER_NEAREST)
        FR.append((g, dmin, hasd & infov, sg))
    cset = set(id(o) for o in cand); others = [o for o in allo if id(o) not in cset]
    def score(objs, want_dir=False, want_expl=False):
        """Returns per object [sup, supBW, beh, beh_lo, sup_lo, n_end, n_expl, dir_x, dir_y]"""
        R = np.zeros((len(objs), 10))
        Z0 = np.array([PW.geom(o)[0] for o in objs])
        for (g, dmin, hv0, sg) in FR:
            ID, DZ, RX, RY, c2w = PW.zbuf(S, g, objs, W, H); mo = (ID >= 0) & (DZ < 70) & hv0
            if not mo.any(): continue
            ys, xs = np.nonzero(mo); q = DZ[ys, xs]; ii = ID[ys, xs]; dl = dmin[ys, xs]; s = sg[ys, xs]
            Rw = c2w[:3, :3]; t0 = c2w[:3, 3]; dirs = np.c_[RX[ys, xs], RY[ys, xs], np.ones(len(q))] @ Rw.T
            wz = t0[2] + dirs[:, 2] * q - Z0[ii]
            sup = np.abs(dl - q) < 0.04 * q + 0.35; beh = dl > q + np.maximum(1.5, 0.08 * q); lo = wz < 2.5
            bw = sup & np.isin(s, (2, 3, 4))
            for c, m in ((0, sup), (1, bw), (2, beh), (3, beh & lo), (4, sup & lo), (9, beh & np.isin(s, (3, 4)))): np.add.at(R[:, c], ii[m], 1)
            if want_dir and beh.any():
                hd = dirs[beh, :2]; hd = hd / np.maximum(np.linalg.norm(hd, axis=1, keepdims=True), 1e-6)
                np.add.at(R[:, 7], ii[beh], hd[:, 0]); np.add.at(R[:, 8], ii[beh], hd[:, 1])
            if want_expl and beh.any():
                bi = np.nonzero(beh)[0]
                ze = t0[2] + dirs[bi, 2] * dl[bi] - Z0[ii[bi]]
                oset = set(id(x) for x in objs); rest = [x for x in allo if id(x) not in oset]
                _, DZr, _, _, _ = PW.zbuf(S, g, rest, W, H) if rest else (None, np.full((H, W), np.inf, np.float32), 0, 0, 0)
                ex = np.zeros(len(bi), bool)
                for oi in np.unique(ii[bi]):
                    sel = ii[bi] == oi; zo = DZr[ys[bi[sel]], xs[bi[sel]]]
                    if len(objs) > 1:
                        _, DZt, _, _, _ = PW.zbuf(S, g, [x for k2, x in enumerate(objs) if k2 != oi], W, H); zo = np.minimum(zo, DZt[ys[bi[sel]], xs[bi[sel]]])
                    dd_ = dl[bi[sel]]; ex[sel] = (np.abs(dd_ - zo) < 0.06 * dd_ + 0.6) | (dd_ > zo)
                ex |= ze < 0.6
                np.add.at(R[:, 5], ii[bi], 1); np.add.at(R[:, 6], ii[bi][ex], 1)
        return R
    R0 = score(cand, want_dir=True)
    # candidates
    todo = [i for i in range(len(cand)) if R0[i, 2] >= RB * R0[i, 0] and R0[i, 2] >= 4000]   # v5: relaxed to beh >= RB*sup (move/shrink only, no delete)
    if not todo: stat['untouched'] = len(cand); return finish()
    RE = score([cand[i] for i in todo], want_expl=True)
    otherfp = []
    for o in S['objects']:
        if str(o.get('category')).lower() in ('wall', 'building', 'house') and (o.get('poly') or o.get('parts')):
            t = to_poly(o)
            if t is not None and t[0].area > 1: otherfp.append((id(o), t[0]))
    rm = set(); add = []
    for jj, i in enumerate(todo):
        o = cand[i]; fp, z0, z1 = PP[i]; r0 = R0[i]
        dv = r0[7:9]; dv = dv / max(np.linalg.norm(dv), 1e-6)
        strong = r0[2] >= RA * r0[0]
        rec = dict(strong=bool(strong), id=o['id'], cat=str(o['category']), h=round(z1 - z0, 1), sup=int(r0[0]), supBW=int(r0[1]), beh=int(r0[2]), beh_lo=int(r0[3]), sup_lo=int(r0[4]),
                   n_end=int(RE[jj, 5]), expl=round(float(RE[jj, 6] / max(RE[jj, 5], 1)), 2), dir=[round(float(x), 2) for x in dv], behWF=round(float(r0[9] / max(r0[2], 1)), 2))
        thin = str(o['category']).lower() == 'wall' or PW.geom(o)[3] <= 1.0
        # proposals
        props = []
        t = np.asarray(fp.exterior.coords)[:, :2] @ dv; depth = float(t.max() - t.min()); n = np.array([-dv[1], dv[0]])
        for dd in DS:
            props.append(('move', dd, Polygon(np.asarray(fp.exterior.coords)[:, :2] + dv * dd)))
            if dd <= depth - 2.0 and dd <= DMAX and o.get('poly'):   # v7: shrink only poly objects (shrinking parts objects yields convex-hull shapes)
                BIG = 1e4; c0 = float(t.min()) + dd
                hp = Polygon([dv * c0 + n * BIG, dv * (c0 + BIG) + n * BIG, dv * (c0 + BIG) - n * BIG, dv * c0 - n * BIG])
                g2 = fp.intersection(hp)
                if not g2.is_empty and g2.area > 2: props.append(('trim', dd, g2))
        best = None
        if props:
            pobjs = [mvparts(o, dv * p[1], k) if (p[0] == 'move' and not o.get('poly')) else mk(o, p[2], z0, z1, k) for k, p in enumerate(props)]   # v7: parts objects keep their original parts shape when translated
            RP = np.zeros((len(pobjs), 10))
            for k, po in enumerate(pobjs): RP[k] = score([po])[0]
            sc = RP[:, 0] - RP[:, 2]
            def ovl(k): return sum(props[k][2].intersection(f2).area for oid, f2 in otherfp if oid != id(o)) / max(props[k][2].area, 1e-6)
            def good(rp):
                if strong: return rp[0] >= 1.5 * rp[2] and rp[0] >= max(3 * r0[0], 3000) and rp[1] >= 0.5 * rp[0]
                return rp[0] >= 1.5 * rp[2] and rp[0] >= 1.2 * r0[0] + 2000 and rp[2] <= 0.5 * r0[2] and rp[1] >= 0.5 * rp[0]   # v5 weak candidates: support clearly increased, pass-through halved
            k = int(np.argmax(sc)); rp = RP[k]; ov = ovl(k)
            rec['best'] = dict(kind=props[k][0], d=props[k][1], sup=int(rp[0]), supBW=int(rp[1]), beh=int(rp[2]), overlap=round(float(ov), 2))
            if strong and good(rp) and ov >= 0.5 and DELOK and r0[3] >= 2 * r0[4]:   # another building already sits on the LiDAR facade -> this one is a duplicate fake building in front
                rm.add(id(o)); stat['remove'] += 1; rec['act'] = 'remove'; rec['why'] = 'dup'; log.append(rec); continue
            # v3: move/shrink only within <= DMAX m (farther = another building, not a misplacement); thin walls are not moved
            okk = [kk for kk in range(len(props)) if props[kk][1] <= DMAX]
            if MOVEOK and not thin and okk:
                k = max(okk, key=lambda kk: sc[kk]); rp = RP[k]; ov = ovl(k)
                rec['bestnear'] = dict(kind=props[k][0], d=props[k][1], sup=int(rp[0]), supBW=int(rp[1]), beh=int(rp[2]), overlap=round(float(ov), 2))
                if good(rp) and ov <= 0.3: best = (props[k], pobjs[k])
        if best is not None:
            (kind, dd, g2), po = best
            pv = o.get('provenance'); pv = dict(pv) if isinstance(pv, dict) else ({'src': pv} if pv is not None else {})
            pv['r3move_v41'] = dict(kind=kind, d=dd, dir=rec['dir'], note='true LiDAR: LiDAR passes through the original position extensively; moved to the LiDAR facade by propose-verify')
            po['provenance'] = pv; po['id'] = o['id'] + ('__mv' if kind == 'move' else '__tr')
            rm.add(id(o)); add.append(po); stat[kind] += 1; rec['act'] = 'carve' if kind == 'trim' else 'move'; rec['act2'] = kind; log.append(rec); continue
        if DELOK and strong and str(o['category']).lower() != 'wall' and rec['expl'] >= 0.6 and r0[0] <= 0.25 * r0[2] and r0[3] >= max(3000, 3 * r0[4]) and rec['behWF'] < 0.3 and RE[jj, 5] >= 300:   # v3: heavy pass-through also required at the bottom; not deleted if the photo at the pass-through spot is wall/fence (open railing)
            rm.add(id(o)); stat['remove'] += 1; rec['act'] = 'remove'; rec['why'] = 'expl'; log.append(rec); continue
        stat['untouched'] += 1; rec['act'] = 'none'; log.append(rec)
    stat['untouched'] += len(cand) - len(todo)
    if rm: S['objects'] = [o for o in S['objects'] if id(o) not in rm] + add
    finish()
if __name__ == '__main__':
    a = sys.argv[1:]; lg = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; del a[i:i + 2]
    main(a[0], a[1], a[2], logp=lg)
