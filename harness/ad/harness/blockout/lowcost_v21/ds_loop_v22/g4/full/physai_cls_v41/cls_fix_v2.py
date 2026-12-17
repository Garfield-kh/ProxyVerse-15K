#!/usr/bin/env python3
"""cls_fix.py SCENE_IN SCENE_OUT KEY TAGDIR [--log LOG] (physai_cls_v41 per-class changes, v2: signs require sky + pole/sign >= 0.2)
Reads TAGDIR/<key>/cand.json (rule statistics) + ask.json (Qwen answers on two frames, counted only when they agree) and replaces geometry per class:
 sign  -> thin board (thickness 0.3, width <= 12 m, height = 0.4x total height clamped to [1,5], top = min(original top, LiDAR p98)) + 1/2 poles; requires photo building-wall < 0.7 or sky + pole/sign >= 0.2
 hedge -> category=hedge, green, height = measured LiDAR p95 clamped to [0.8,3.0] and <= original height (no LiDAR -> min(original height,2.0)); requires photo vegetation >= 0.2
 fence -> posts every 2.5 m + top/middle/bottom rails, height = LiDAR p90 clamped to [1.0,2.5] (no LiDAR -> min(original height,1.8)); requires photo building-wall < 0.6
 vehicle -> recorded only. Other classes unchanged. Only non-tilted (upright) units are changed."""
import json, os, sys, numpy as np, cv2
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_wall_v40')
sys.path.insert(0, D); import pwall_fix_final as PW
HEDGE = [0.34496, 0.5162, 0.29372]; BOARD = [0.86, 0.86, 0.83]; POST = [0.36, 0.36, 0.38]; FEN = [0.42, 0.42, 0.44]
def rotz(a): c, s = np.cos(a), np.sin(a); return [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]
def box(c, size, a, rgb, role): return dict(shape='box', center=[float(x) for x in c], size=[float(x) for x in size], R=rotz(a), rgb=rgb, role=role)
def cyl(xy, z0, z1, d, rgb, role): return dict(shape='cyl', center=[float(xy[0]), float(xy[1]), float((z0 + z1) / 2)], size=[d, d, float(z1 - z0)], R=np.eye(3).tolist(), axis=2, rgb=rgb, role=role)
def units(o):
    """[(cx, cy, L, W, ang, z0, z1)]: one minAreaRect per poly; one per upright part for parts objects. Tilted -> None"""
    U = []
    if o.get('poly'):
        P = np.asarray(o['poly'], float); z0 = float(P[:, 2].min()) if P.shape[1] > 2 else 0.0
        (cx, cy), (a, b), ang = cv2.minAreaRect(P[:, :2].astype(np.float32)); t = np.deg2rad(ang)
        if a < b: a, b, t = b, a, t + np.pi / 2
        U.append((cx, cy, a, b, t, z0, z0 + float(o.get('height') or 0)))
    else:
        for p in o.get('parts') or []:
            if p.get('center') is None or p.get('size') is None: continue
            if not PW.upright(p): return None
            C = PW.part_corners(p); (cx, cy), (a, b), ang = cv2.minAreaRect(C[:, :2].astype(np.float32)); t = np.deg2rad(ang)
            if a < b: a, b, t = b, a, t + np.pi / 2
            U.append((cx, cy, a, b, t, float(C[:, 2].min()), float(C[:, 2].max())))
    return U
def pts_in(P, u, pad_l=0.3, pad_w=0.4):
    cx, cy, L, Wd, t = u[:5]; ax = np.array([np.cos(t), np.sin(t)]); n = np.array([-ax[1], ax[0]])
    d = P[:, :2] - [cx, cy]; m = (np.abs(d @ ax) <= L / 2 + pad_l) & (np.abs(d @ n) <= Wd / 2 + pad_w)
    return P[m]
def main(sin, sout, key, td, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    S = json.load(open(sin)); R = json.load(open(f'{td}/{key}/cand.json'))
    try: A = json.load(open(f'{td}/{key}/ask.json'))
    except FileNotFoundError: A = {}
    pf = f'{PW.ST}/{key}/materials/points.npz'; P = np.load(pf)['P'][:, :3] if os.path.exists(pf) else np.zeros((0, 3))
    CI = {c['id']: c for c in R['cands']}; log = []; stat = dict(sign=0, hedge=0, fence=0, vehicle_log=0, blocked=0)
    for oi, o in enumerate(S['objects']):
        a = A.get(o.get('id'))
        if not a or not a.get('cls') or a['cls'] in ('building', 'wall', 'tree', 'other'): continue
        cls = a['cls']; c = CI[o['id']]; sg = c['seg']; rec = dict(id=o['id'], cat=c['cat'], cls=cls, ans=a['ans'], h=c['h'], seg=sg)
        if cls == 'vehicle': stat['vehicle_log'] += 1; rec['act'] = 'log'; log.append(rec); continue
        ok = dict(sign=sg['bw'] < 0.8 and sg['sky'] + sg['signpole'] >= 0.2,   # v2: sky / pole-sign must be visible around a sign (a small kiosk under a billboard frame in n5ad7b10a was taken as a sign)
                   hedge=sg['veg'] >= 0.2, fence=sg['bw'] < 0.6).get(cls, False)
        U = units(o)
        if U and cls in ('fence', 'hedge') and max(u[3] for u in U) > (2.0 if cls == 'fence' else 4.0): stat['blocked'] += 1; rec['act'] = 'blocked_fat'; log.append(rec); continue
        if not ok or not U: stat['blocked'] += 1; rec['act'] = 'blocked_seg' if not ok else 'blocked_tilt'; log.append(rec); continue
        z0 = min(u[5] for u in U); z1 = max(u[6] for u in U)
        # ground: 3rd percentile of LiDAR points within the footprint dilated by 1.5 m (bottoms of objects on slopes are often buried)
        G = np.concatenate([pts_in(P, u, 1.5, 1.5) for u in U]) if len(P) else np.zeros((0, 3))
        base = z0
        if len(G) >= 30:
            g = float(np.percentile(G[:, 2], 3))
            if z0 + 0.3 < g < z0 + 3.0 and g < z1 - 0.5: base = g   # after raising the ground at least 0.5 m must remain, otherwise the height would go negative; not raised
        Q = np.concatenate([pts_in(P, u) for u in U]) if len(P) else np.zeros((0, 3)); Q = Q[(Q[:, 2] > base + 0.2) & (Q[:, 2] < z1 + 1.0)]
        lid = None if len(Q) < 30 else Q[:, 2]
        parts = []
        if cls == 'hedge':
            H = float(np.clip(np.percentile(lid, 95) - base, 0.8, 3.0)) if lid is not None else min(z1 - base, 2.0); H = min(H, z1 - base)
            for u in U: parts.append(box([u[0], u[1], base + H / 2], [max(u[2], 0.3), float(np.clip(u[3], 0.6, 4.0)), H], u[4], HEDGE, 'body'))
            o['category'] = 'hedge'; rec['newh'] = round(H, 2)
        elif cls == 'fence':
            H = float(np.clip(np.percentile(lid, 90) - base, 1.0, 2.5)) if lid is not None else min(z1 - base, 1.8); H = min(H, max(z1 - base, 1.0))
            for u in U:
                ax = np.array([np.cos(u[4]), np.sin(u[4])]); L = u[2]; n = max(2, int(np.ceil(L / 2.5)) + 1)
                for s in np.linspace(-L / 2, L / 2, n): parts.append(box([u[0] + ax[0] * s, u[1] + ax[1] * s, base + H / 2], [0.08, 0.08, H], u[4], FEN, 'post'))
                for zz in (H - 0.04, H * 0.5, 0.15): parts.append(box([u[0], u[1], base + zz], [L, 0.05, 0.06], u[4], FEN, 'rail'))
            o['category'] = 'fence'; rec['newh'] = round(H, 2)
        elif cls == 'sign':
            top = min(z1, float(np.percentile(lid, 98))) if lid is not None else z1; tot = top - base
            if tot < 2.0: stat['blocked'] += 1; rec['act'] = 'blocked_low'; log.append(rec); continue
            u = max(U, key=lambda u: u[2] * (u[6] - u[5])); bw = float(min(u[2], 12.0)); bh = float(np.clip(0.4 * tot, 1.0, 5.0))
            ax = np.array([np.cos(u[4]), np.sin(u[4])]); bot = top - bh
            parts.append(box([u[0], u[1], top - bh / 2], [bw, 0.3, bh], u[4], BOARD, 'face'))
            offs = [0.0] if bw <= 4 else [-0.3 * bw, 0.3 * bw]; dpo = 0.25 if bw <= 4 else 0.4
            for s in offs: parts.append(cyl([u[0] + ax[0] * s, u[1] + ax[1] * s], base, bot + 0.05, dpo, POST, 'post'))
            o['category'] = 'sign'; rec['board'] = [round(bw, 1), round(bh, 1), round(bot - base, 1)]
        # unified form: parts + one static enclosing box; poly removed
        for kk in ('poly', 'height', 'thickness', 'lparts'): o.pop(kk, None)
        C = np.concatenate([PW.part_corners(p) for p in parts]); lo, hi = C.min(0), C.max(0)
        o['parts'] = parts; o['boxes'] = [dict(frame=-1, center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())]; o['kind'] = 'static'
        pv = o.get('provenance'); msg = f'physai_cls_v41 v2: qwen {a["ans"]} -> {cls}'
        if isinstance(pv, dict): pv['physai_cls_v41'] = msg
        else: o['provenance'] = (str(pv) + '; ' if pv else '') + msg
        stat[cls] += 1; rec['act'] = 'changed'; rec['base'] = round(base - z0, 2); rec['nlid'] = 0 if lid is None else len(lid); log.append(rec)
    os.makedirs(os.path.dirname(os.path.abspath(sout)), exist_ok=True)
    json.dump(S, open(sout + '.new', 'w'), allow_nan='NaN' in open(sin).read()); os.replace(sout + '.new', sout)
    if logp: json.dump(dict(key=key, stat=stat, log=log), open(logp + '.new', 'w'), ensure_ascii=False, indent=1); os.replace(logp + '.new', logp)
    print(key, stat)
if __name__ == '__main__':
    a = sys.argv[1:]; lg = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(*a[:4], logp=lg)
