#!/usr/bin/env python3
"""tc_fix.py (v4: crown R keeps only yaw, crown horizontal long/short axis <= 1.5, ratio checks: crown width >= half the original, crown height >= 0.6 crown width, crown base <= 70% of tree height, reverted otherwise) SCENE_IN SCENE_OUT KEY [--log LOG.json] (physai_tree_v41 task 1: crowns covering / inside buildings -> shrunk by real LiDAR, rules only, no tree deleted)
1) photo camera z-buffer (every 3rd frame, 512x288, all non-ground objects): photo segmentation distribution of the pixels where each tree (tree/palm tree) is the nearest surface.
   Candidates: visible >= 1500 px, >= 2 frames with >= 150 px; photo building-wall fraction bw >= TC_BW(0.4) and bw > vegetation fraction.
2) photo-semantic LiDAR points (points_static_sem.npz) inside the union box of the crown (role=crown or ell/cone/sph parts, dilated by 0.3 m): vegetation nv, building-wall nb.
   Changed if nv >= TC_NV(12) and nb >= max(30, 0.5*nv) (many building-wall points in the crown box = crown reaches into a building).
   New crown box = vegetation points p2-p98 dilated by 0.4 m (at least 1.5 m horizontal, 1.2 m vertical; v2; v3 each horizontal axis <= crown height/0.45 to avoid flat discs) intersected with the old crown box -- shrink only, movement follows from shrinking; changed only if new volume <= 0.75 old and horizontal crown-centre shift <= 2 m (v2).
   Each crown part is scaled per axis; the trunk xy follows the crown centre; trunk top not above the new crown centre and not below new crown base + 0.2.
   nv < TC_NV: unchanged, recorded as no_veg only (mostly a building drawn as a tree; by rule not deleted).
3) re-check: redo the z-buffer in frames where the tree is visible; the photo building-wall pixels covered by this tree must drop by >= 25%, and (building-wall drop - 2x vegetation drop) > 0, otherwise reverted.
Gold, night (night_tier or median brightness of the upper photo half < 70), no change: copied byte-identical. provenance adds tc_fix_v41."""
import json, os, sys, shutil, glob, copy, numpy as np, cv2
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
sys.path.insert(0, G4 + '/physai_wall_v40'); import pwall_fix_final as PW
GOLD = set(t.split('/')[-2] if '/' in t else t for x in (open(G4 + '/physai_wall_v40/list_gold.txt') if os.path.exists(G4 + '/physai_wall_v40/list_gold.txt') else ()) for t in x.split())
NIGHT = set((json.load(open(G4 + '/chain_physai_v40/night_tier.json'))['keys'] if os.path.exists(G4 + '/chain_physai_v40/night_tier.json') else []))
FLAT = ('terrain','road','ground','sidewalk','marking','curb','crosswalk','lane','parking','grass')
TREE = ('tree','palm tree')
BWT = float(os.environ.get('TC_BW', 0.4)); NVT = int(os.environ.get('TC_NV', 12)); TC_SH = float(os.environ.get('TC_SH', 2.0))
W, H = 512, 288
def is_crown(p): return p.get('role') == 'crown' or (p.get('shape') in ('ell','cone','sph') and p.get('role') not in ('trunk','tree_trunk'))
def is_trunk(p): return p.get('role') in ('trunk','tree_trunk') or (p.get('shape') == 'cyl' and not is_crown(p))
def pbox(p):
    c = np.asarray(p['center'], float); e = np.abs(np.asarray(p.get('R') or np.eye(3), float)) @ (np.asarray(p['size'], float) / 2); return c - e, c + e
ASP = float(os.environ.get('TC_ASP', 1.5))
def yaw_only(R):
    """v4: crowns may only rotate about the vertical axis -- rebuilt from the horizontal heading of R (any pitch/roll removed)"""
    R = np.asarray(R if R is not None else np.eye(3), float); x = R[:, 0].copy(); x[2] = 0
    if np.linalg.norm(x) < 1e-6: x = np.array([1., 0, 0])
    x /= np.linalg.norm(x); return np.stack([x, np.cross([0, 0, 1.], x), [0, 0, 1.]], 1)
def crown_box(o):
    B = [pbox(p) for p in o.get('parts') or [] if is_crown(p) and p.get('center') is not None]
    if not B: return None
    return np.min([b[0] for b in B], 0), np.max([b[1] for b in B], 0)
def stats(S, st, allo, idx_set, frames):
    """Returns {i: [bw, veg, tot, nfr]} and the visible frames"""
    out = {i: np.zeros(4, np.int64) for i in idx_set}; vis = set()
    tset = np.zeros(len(allo) + 1, bool); tset[list(idx_set)] = True
    for f in frames:
        sp = f'{st}/labels/seg/{f:05d}.png'
        if not os.path.exists(sp): continue
        ID, DZ, _, _, _ = PW.zbuf(S, f, allo, W, H)
        idx = np.where(ID >= 0, ID, len(allo)); mt = tset[idx] & (DZ < 80)
        if not mt.any(): continue
        sg = cv2.resize(cv2.imread(sp, -1), (W, H), interpolation=cv2.INTER_NEAREST)
        for i in np.unique(idx[mt]):
            m = mt & (idx == i); n = int(m.sum()); s = sg[m]
            out[i] += [int(np.isin(s, (2, 3)).sum()), int((s == 8).sum()), n, int(n >= 150)]
            if n >= 50: vis.add(f)
    return out, sorted(vis)
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key)
    def wl():
        if logp: json.dump(log, open(logp + '.new', 'w'), ensure_ascii=False, indent=1); os.replace(logp + '.new', logp)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    if key in GOLD and not os.environ.get('TC_GOLD_TEST'): return same('gold')
    if key in NIGHT: return same('night_tier')
    st = f'{PW.ST}/{key}/materials'; br = []
    for fp in sorted(glob.glob(st + '/frames_all/*.jpg'))[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    if not br or float(np.median(br)) < 70: return same('night_dark')
    S = json.load(open(sin))
    allo = [o for o in S['objects'] if (o.get('poly') or o.get('parts')) and str(o.get('category')).lower() not in FLAT and o.get('kind') != 'dynamic']
    ti = [i for i, o in enumerate(allo) if str(o.get('category')).lower() in TREE and crown_box(o) is not None]
    if not ti: return same('no_tree')
    NF = len(S['frames'])
    A, vis = stats(S, st, allo, set(ti), range(0, NF, 5))
    z = np.load(st + '/points_static_sem.npz'); X = z['xyz'].astype(float); sem = z['sem']; cl = list(z['seg_classes'])
    V = cl.index('vegetation'); BWc = [cl.index('building'), cl.index('wall')]
    rows = []; plan = {}
    for i in ti:
        bw, veg, tot, nfr = A[i]
        if tot < 1500 or nfr < 2: continue
        fb, fv = bw / tot, veg / tot
        if fb < BWT or fb <= fv: continue
        o = allo[i]; lo, hi = crown_box(o)
        m = (X >= lo - 0.3).all(1) & (X <= hi + 0.3).all(1); nv = int((sem[m] == V).sum()); nb = int(np.isin(sem[m], BWc).sum())
        r = dict(id=o['id'], px=int(tot), bw=round(fb, 2), veg=round(fv, 2), nv=nv, nb=nb, old=np.round(hi - lo, 2).tolist())
        if nb < max(30, 0.5 * nv): r['act'] = 'few_bld_pts'; rows.append(r); continue
        if nv < NVT: r['act'] = 'no_veg'; rows.append(r); continue
        Q = X[m & (sem == V)]; ql, qh = np.percentile(Q, 2, 0) - 0.4, np.percentile(Q, 98, 0) + 0.4
        mid = (ql + qh) / 2; half = np.maximum((qh - ql) / 2, [0.75, 0.75, 0.6]); ql, qh = mid - half, mid + half
        nl, nh = np.maximum(lo, ql), np.minimum(hi, qh)
        hz = (nh - nl)[2] / 0.45   # v3: no flattening into discs (8a33045f crown shrank to a 5.5x1.8x1.5 disc): each horizontal axis <= crown height/0.45, shrunk around the vegetation centre (shrink only)
        for ax in (0, 1):
            if nh[ax] - nl[ax] > hz:
                c0 = float(np.clip(mid[ax], nl[ax] + hz / 2, nh[ax] - hz / 2)); nl[ax], nh[ax] = c0 - hz / 2, c0 + hz / 2
        if (nh - nl < 1.0).any(): r['act'] = 'degenerate'; rows.append(r); continue
        if np.prod(nh - nl) > 0.75 * np.prod(hi - lo): r['act'] = 'small_shrink'; rows.append(r); continue
        if np.linalg.norm(((nl + nh) / 2 - (lo + hi) / 2)[:2]) > TC_SH: r['act'] = 'big_shift'; rows.append(r); continue   # v2: horizontal shift <= 2 m
        r['new'] = np.round(nh - nl, 2).tolist(); r['shift'] = np.round((nl + nh) / 2 - (lo + hi) / 2, 2).tolist(); r['act'] = 'try'
        plan[i] = (lo, hi, nl, nh); rows.append(r)
    log['trees'] = rows
    if not plan: return same('none')
    S2 = copy.deepcopy(S); id2o = {o['id']: o for o in S2['objects']}; bad4 = {}
    for i, (lo, hi, nl, nh) in plan.items():
        o = id2o[allo[i]['id']]; s = (nh - nl) / (hi - lo); dxy = ((nl + nh) / 2 - (lo + hi) / 2)[:2]
        for p in o['parts']:
            if is_crown(p):
                c = np.asarray(p['center'], float); R = yaw_only(p.get('R'))
                p['center'] = (nl + (c - lo) * s).tolist(); p['R'] = R.tolist()
                sz = np.asarray(p['size'], float) * np.sqrt((R ** 2 * (s ** 2)[:, None]).sum(0))
                if sz[0] > ASP * sz[1]: sz[0] = ASP * sz[1]   # v4: crown horizontal long/short axis <= 1.5 (a 3:1 flat sheet looks like a tilted ellipsoid from an angle, n359ce61f/n35e6b2fc)
                if sz[1] > ASP * sz[0]: sz[1] = ASP * sz[0]
                p['size'] = sz.tolist()
        cz0, cz1 = nl[2], nh[2]; czc = (cz0 + cz1) / 2
        for p in o['parts']:
            if is_trunk(p) and p.get('center') is not None:
                c = np.asarray(p['center'], float); sz = np.asarray(p['size'], float); b = c[2] - sz[2] / 2; t = c[2] + sz[2] / 2
                if lo[0] - 0.5 <= c[0] <= hi[0] + 0.5 and lo[1] - 0.5 <= c[1] <= hi[1] + 0.5: c[:2] += dxy
                t = min(t, czc); t = max(t, cz0 + 0.2)
                if t - b > 0.3: c[2] = (b + t) / 2; sz[2] = t - b
                p['center'] = c.tolist(); p['size'] = sz.tolist()
        nb2 = crown_box(o); w0 = max((hi - lo)[:2]); w1 = max((nb2[1] - nb2[0])[:2]); h1 = (nb2[1] - nb2[0])[2]
        gz = min([pbox(p)[0][2] for p in o['parts'] if p.get('center') is not None])
        why = 'r<0.5' if w1 < 0.5 * w0 else 'flat' if h1 < 0.6 * w1 else 'high_base' if (nb2[0][2] - gz) > 0.7 * (nb2[1][2] - gz) else None
        if why: bad4[i] = why; continue   # v4: ratio checks (crown radius >= half the original, crown height >= 0.6 crown width, crown base <= 70% of tree height), reverted otherwise
        if not isinstance(o.get('provenance'), dict): o['provenance'] = {'orig': o['provenance']} if o.get('provenance') is not None else {}   # provenance may be a string
        o['provenance']['tc_fix_v41'] = 'crown fit to photo-veg LiDAR (shrink only): %s -> %s m' % (np.round(hi - lo, 1).tolist(), np.round(nh - nl, 1).tolist())
    for i, why in bad4.items():
        id2o[allo[i]['id']].clear(); id2o[allo[i]['id']].update(copy.deepcopy(allo[i])); plan.pop(i)
        for r in rows:
            if r['id'] == allo[i]['id'] and r.get('act') == 'try': r['act'] = 'v4_' + why
    if not plan: return same('none_v4')
    allo2 = [id2o[o['id']] for o in allo]
    B1, _ = stats(S, st, allo, set(plan), vis); B2, _ = stats(S2, st, allo2, set(plan), vis)
    keep = []
    for r in rows:
        if r.get('act') != 'try': continue
        i = [j for j in plan if allo[j]['id'] == r['id']][0]
        b1, v1 = B1[i][0], B1[i][1]; b2, v2 = B2[i][0], B2[i][1]
        r.update(bw_px=[int(b1), int(b2)], veg_px=[int(v1), int(v2)])
        if b1 > 0 and b2 <= 0.75 * b1 and (b1 - b2) - 2 * (v1 - v2) > 0: r['act'] = 'shrink'; keep.append(r['id'])
        else: r['act'] = 'revert'
    log['shrunk'] = keep
    if not keep: return same('none_after_check')
    K = set(keep); orig = {o['id']: o for o in S['objects']}
    S2['objects'] = [o if o['id'] in K else orig[o['id']] for o in S2['objects']]
    json.dump(S2, open(sout + '.new', 'w')); os.replace(sout + '.new', sout); wl(); print(key, 'shrink', len(keep))
if __name__ == '__main__':
    a = sys.argv[1:]; lg = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(a[0], a[1], a[2], lg)
