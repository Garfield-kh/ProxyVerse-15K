import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
# fixopen.py FINAL_IN FINAL_OUT KEY RUNS.json LOG.json : W381/W382, R1b fixes that do NOT move a whole object (d37: shifting furniture moved real things away).
#  R1b run = solid < .6 m in front of the lens while the sensor reference mesh sees >= .5 m further (strict runs: frac>=.4, ref-near>=1, n>=3).
#  W381 furniture "open front": the camera is looking INTO an open cabinet / washer / drawer. Find the face the wrong rays hit (vote in part-local
#   coords), replace that part by a 4-5 panel shell (2.5 cm panels) with that face removed; if still blocked, also recess the front (cut back the
#   front side, keep >= 30 % depth). Footprint/back/sides stay where they were.
#  W382 wall: (a) push back when the sensor sees a parallel surface right behind the whole visible wall (tight offset), else (b) cut an opening
#   where the wrong rays cross the wall (door-high, >= .8 m wide; a short pier/jamb < 1.2 m that would be mostly cut is removed).
#  verify: re-raycast the run frames with the fixed object alone -> wrong-block fraction < .25 on every run frame, and no camera inside a new panel.
import json, sys, os, glob, copy, numpy as np, open3d as o3d
fi, fo, key, rp, lg = sys.argv[1:6]; T_PAN = .025
WK = (V2B_PROJ + '/data/indoor_v30/nymeria_work')
WALL = {'wall', 'railing', 'partition', 'half_wall', 'column', 'pier', 'stairs', 'staircase', 'glass', 'shower_glass'}
NOSOLID = {'floor', 'ceiling', 'rug', 'ground', 'carpet', 'window', 'curtain', 'picture', 'mirror', 'clock', 'display', 'tv', 'screen', 'human_forearm', 'human_hand',
           'phone', 'person', 'lamp', 'foundation', 'terrain', 'sidewalk', 'plant', 'potted_plant', 'tree', 'shrub', 'door'}
BOXF = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
CORN = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
s = json.load(open(fi)); runs = [r for r in json.load(open(rp)) if r['key'] == key and r['frac'] >= .4 and r['ref'] - r['near'] >= 1.0 and r['n'] >= 3]
ONLY = set(os.environ.get('FX_ONLY', '').split(',')) - {''}
if ONLY: runs = [r for r in runs if r['id'] in ONLY]
FURN = set(os.environ.get('FX_FURN', '').split(',')) - {''}   # furniture ids to try (others: d37 result stays); walls always
frames = {}
for w in glob.glob(f'{os.environ["V2B_HV"]}/e18w/{key}_*_*/scene.json'):
    if not w.split('/')[-2].rsplit('_', 2)[1].isdigit(): continue
    for f in json.load(open(w))['frames']: frames[round(f['t'], 2)] = f
FT = np.array(sorted(frames))
def run_frames(r): return [frames[t] for t in FT[(FT >= r['t0'] - .01) & (FT <= r['t1'] + .01)]]
M = np.load(f'{WK}/segs/{key}/mesh_crop.npz'); rm = o3d.t.geometry.RaycastingScene(); rm.add_triangles(o3d.core.Tensor(M['V'].astype(np.float32)), o3d.core.Tensor(M['F'].astype(np.uint32)))
def solid_parts(objs):
    out = []
    for o in objs:
        cat = str(o.get('category')).split('__#')[0]
        if o.get('kind') in ('human', 'dynamic') or cat in NOSOLID or o.get('wearer'): continue
        for i, p in enumerate(o.get('parts') or []):
            if 'center' in p and 'size' in p: out.append((o['id'], i, p))
    return out
def cast(parts, fr):
    rs = o3d.t.geometry.RaycastingScene()
    for _, _, p in parts:
        R = np.array(p.get('R', np.eye(3))); V = (CORN * np.array(p['size'])) @ R.T + np.array(p['center'])
        rs.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(BOXF.astype(np.uint32)))
    T = np.array(fr['c2w']); K = np.array(fr['K']); c = T[:3, 3]
    u, v = np.meshgrid((np.arange(80) + .5) * 8, (np.arange(60) + .5) * 8)
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3); d /= np.linalg.norm(d, axis=1, keepdims=True)
    dw = d @ T[:3, :3].T; rays = o3d.core.Tensor(np.hstack([np.repeat(c[None], len(dw), 0), dw]).astype(np.float32))
    if parts: a = rs.cast_rays(rays); ds = a['t_hit'].numpy(); g = a['geometry_ids'].numpy()
    else: ds = np.full(len(dw), np.inf); g = np.zeros(len(dw), int)
    dm = rm.cast_rays(rays)['t_hit'].numpy()
    return c, dw, ds, dm, g
def wrong_frac(o, fr):
    c, dw, ds, dm, g = cast(solid_parts([o]), fr); return float(((ds < .6) & np.isfinite(dm) & (dm > ds + .5)).mean())
def loc(p, X): return (np.atleast_2d(X) - np.array(p['center'])) @ np.array(p.get('R', np.eye(3)))
def inside(p, X, m=0.): return np.all(np.abs(loc(p, X)) < np.array(p['size']) / 2 + m, 1)
def upaxis(p): return int(np.argmax(np.abs(np.array(p.get('R', np.eye(3)))[2, :])))
def setbox(p, lo, hi):
    R = np.array(p.get('R', np.eye(3))); c = np.array(p['center']); q = dict(p)
    q['center'] = (c + R @ ((lo + hi) / 2)).round(4).tolist(); q['size'] = (hi - lo).round(4).tolist(); return q
def shell(p, a, sg, cut):
    """panels of part p without face (a, sg); the front is first cut back by `cut` m."""
    h = np.array(p['size']) / 2; lo0, hi0 = -h.copy(), h.copy()
    if sg > 0: hi0[a] -= cut
    else: lo0[a] += cut
    out = []
    for b in range(3):
        for sb in (1, -1):
            if b == a and sb == sg: continue
            t = min(T_PAN, (hi0[b] - lo0[b]) / 4); lo, hi = lo0.copy(), hi0.copy()
            if sb > 0: lo[b] = hi[b] - t
            else: hi[b] = lo[b] + t
            out.append(setbox(p, lo, hi))
    return out
def gather(o, rr):
    """wrong rays of runs rr that hit object o in the full scene: list of (frame, part index, hit point, ds, dm)."""
    allp = solid_parts(s['objects']); out = []
    for r in rr:
        for fr in run_frames(r):
            c, dw, ds, dm, g = cast(allp, fr); wr = (ds < .6) & np.isfinite(dm) & (dm > ds + .5)
            for j in np.nonzero(wr)[0]:
                oid, pi, _ = allp[int(g[j])]
                if oid == o['id']: out.append((fr, pi, c + dw[j] * ds[j], ds[j], dm[j], dw[j]))
    return out
log = []; byobj = {}; emptied = set()
for r in runs: byobj.setdefault(r['id'], []).append(r)
for oid, rr in byobj.items():
    o = next((x for x in s['objects'] if x['id'] == oid), None)
    if o is None: continue
    cat = str(o.get('category')).split('__#')[0]; fr = [f for r in rr for f in run_frames(r)]; C = np.array([np.array(f['c2w'])[:3, 3] for f in fr])
    before = copy.deepcopy(o); ps = [p for p in o.get('parts') or [] if 'center' in p]; o['parts'] = ps
    W = gather(o, rr); act = None; info = {}
    if not W: log.append(dict(key=key, id=oid, cat=cat, act='report_nohits', t=[[r['t0'], r['t1']] for r in rr])); continue
    pis, cn = np.unique([w[1] for w in W], return_counts=True)
    iswall = cat in WALL or any(w in cat for w in ('wall', 'shell', 'pier', 'glass', 'jamb')) or any(w in oid for w in ('wall', 'pier', 'jamb', 'cheek', 'return', 'closure'))
    if not iswall and FURN and oid not in FURN:
        o.clear(); o.update(before); continue
    if not iswall:   # ---------------- W381 open front
        newps = list(ps); plan = []
        for pi in pis:
            p = ps[pi]; X = np.array([w[2] for w in W if w[1] == pi]); L = loc(p, X); h = np.array(p['size']) / 2
            f = np.abs(L) / h; ax = np.argmax(f, 1); sg = np.sign(L[np.arange(len(L)), ax]).astype(int)
            fc = {}
            for a_, s_ in zip(ax, sg): fc[(int(a_), int(s_))] = fc.get((int(a_), int(s_)), 0) + 1
            (a, sgn), nv = max(fc.items(), key=lambda kv: kv[1])
            if a == upaxis(p) and sgn < 0: continue
            plan.append((pi, a, sgn, nv / len(L)))
        if plan:
            wb0 = [wrong_frac(before, f) for f in fr]
            for cut_frac in (0, .2, .4, .6, .7):
                trial = list(ps); repl = {}
                for pi, a, sgn, _ in plan:
                    repl[pi] = shell(ps[pi], a, sgn, cut_frac * ps[pi]['size'][a])
                trial = [q for i, p in enumerate(ps) for q in (repl[i] if i in repl else [p])]
                o['parts'] = trial
                wa = [wrong_frac(o, f) for f in fr]; camin = any(inside(q, C, .03).any() for i in repl for q in repl[i])
                if os.environ.get('FX_DBG'): print('DBG', oid, cut_frac, plan, [round(x, 2) for x in wa], camin, [list(np.round(ps[pi]['size'], 2)) for pi, *_ in plan])
                if (max(wa) < .3 or (np.mean(wa) <= .4 * np.mean(wb0) and max(wa) < .4)) and not camin:   # furniture: the back/bottom panel of a shallow cabinet may stay inside .6 m
                    act = 'open_front' + (' recess %.0f%%' % (cut_frac * 100) if cut_frac else ''); info = dict(faces=[[int(pi), int(a), int(sgn), round(v, 2)] for pi, a, sgn, v in plan]); break
            if not act: o['parts'] = ps
    else:            # ---------------- W382 wall
        pi = int(pis[np.argmax(cn)]); p = ps[pi]; up = upaxis(p); hz = [a for a in range(3) if a != up]; th = min(hz, key=lambda a: p['size'][a]); lg_ = [a for a in hz if a != th][0]
        h = np.array(p['size']) / 2; R = np.array(p.get('R', np.eye(3))); nrm = R[:, th] * np.sign(((C.mean(0) - np.array(p['center'])) @ R[:, th]) or 1)   # towards camera
        # (a) push-back test over ALL rays of the run frames that hit this part
        offs = []; us = []
        allp = solid_parts(s['objects'])
        for f in fr:
            c, dw, ds, dm, g = cast(allp, f); ok = np.isfinite(ds) & np.isfinite(dm)
            for j in np.nonzero(ok)[0]:
                oi, pj, _ = allp[int(g[j])]
                if oi == oid and pj == pi: offs.append((dm[j] - ds[j]) * abs(dw[j] @ nrm)); us.append(loc(p, c + dw[j] * ds[j])[0, lg_])
        offs = np.array(offs); us = np.array(us)
        Lw = loc(p, np.array([w[2] for w in W if w[1] == pi])); u0, u1 = Lw[:, lg_].min(), Lw[:, lg_].max(); v0, v1 = Lw[:, up].min(), Lw[:, up].max()
        info = dict(n_rays=len(offs), off_med=round(float(np.median(offs)), 2) if len(offs) else None, off_iqr=round(float(np.subtract(*np.percentile(offs, [75, 25]))), 2) if len(offs) else None,
                    u_span_visible=round(float(us.max() - us.min()), 2) if len(us) else 0, len=round(2 * h[lg_], 2))
        tight = len(offs) >= 200 and np.median(offs) > .4 and (offs > .25).mean() > .8 and np.subtract(*np.percentile(offs, [75, 25])) < .3
        if tight:
            d = float(min(.8, np.median(offs))); q = dict(p, center=(np.array(p['center']) - nrm * d).round(4).tolist())
            if not inside(q, C, .05).any():
                o['parts'] = ps[:pi] + [q] + ps[pi + 1:]
                if max(wrong_frac(o, f) for f in fr) < .25: act = 'push_back %.2f' % d
                else: o['parts'] = ps
        if not act:
            a0, a1 = u0 - .1, u1 + .1
            if a1 - a0 < .8: m = (a0 + a1) / 2; a0, a1 = m - .4, m + .4
            a0, a1 = max(a0, -h[lg_]), min(a1, h[lg_])
            bot = -h[up]   # door-shaped: always from the wall bottom (a mid-height hole next to a walked path is not physical)
            top = max(v1 + .15, -h[up] + 2.05); full = top > h[up] - .25
            pieces = []
            lo, hi = -h.copy(), h.copy()
            if a0 > -h[lg_] + .1: l2, h2 = lo.copy(), hi.copy(); h2[lg_] = a0; pieces.append(setbox(p, l2, h2))
            if a1 < h[lg_] - .1: l2, h2 = lo.copy(), hi.copy(); l2[lg_] = a1; pieces.append(setbox(p, l2, h2))
            if not full: l2, h2 = lo.copy(), hi.copy(); l2[lg_], h2[lg_] = a0, a1; l2[up] = top; pieces.append(setbox(p, l2, h2))
            if bot > -h[up] + .05: l2, h2 = lo.copy(), hi.copy(); l2[lg_], h2[lg_] = a0, a1; h2[up] = bot; pieces.append(setbox(p, l2, h2))
            cutfrac = (a1 - a0) / (2 * h[lg_])
            if cutfrac > .85 and 2 * h[lg_] >= 1.2: pieces = None   # a long wall that would be mostly cut: not an opening, report
            if pieces is not None:
                o['parts'] = ps[:pi] + pieces + ps[pi + 1:]
                if max(wrong_frac(o, f) for f in fr) < .25 and not any(inside(q, C, .03).any() for q in pieces):
                    act = 'cut_opening %.2fx%s m' % (a1 - a0, 'full' if full else '%.2f' % (top - bot)) if pieces else 'remove_pier'
                    info.update(hole_u=[round(float(a0), 2), round(float(a1), 2)], hole_v=[round(float(bot), 2), round(float(top), 2)])
                else: o['parts'] = ps
    if not act:
        o.clear(); o.update(before); log.append(dict(key=key, id=oid, cat=cat, act='report_nofix', wall=bool(iswall), t=[[r['t0'], r['t1']] for r in rr], **info)); continue
    if not o['parts']: emptied.add(oid)
    if o.get('boxes') is not None: o['boxes'] = [dict(q, frame=-1) for q in o['parts']] if o['parts'] else []
    wb = [wrong_frac(before, f) for f in fr]; wa = [wrong_frac(o, f) for f in fr]
    log.append(dict(key=key, id=oid, cat=cat, act=act, wall=bool(iswall), t=[[r['t0'], r['t1']] for r in rr], wrong_before=round(max(wb), 2), wrong_after=round(max(wa), 2), **info))
s['objects'] = [x for x in s['objects'] if x['id'] not in emptied]
json.dump(s, open(fo, 'w')); json.dump(log, open(lg, 'w'), indent=0)
for l in log: print(l)
