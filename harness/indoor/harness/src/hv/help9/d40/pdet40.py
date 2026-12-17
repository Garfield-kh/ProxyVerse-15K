# pdet40.py SCENE SAMDIR OUT.json : W401 person-layer detector (d40).
#  pen  : person body (SMPL-24 joints -> capsule samples) inside static furniture parts (parts shrunk 2 cm; pelvis/hip/thigh points ignored on seats so sitting is allowed);
#         frame flagged when >= PEN_F of body samples are inside; event = >= 8 consecutive flagged frames.  vol ~ frac * 0.07 m^3.
#  gap  : frames missing inside a person track (>= 3 frames).
#  vanish: a person track ends (or a gap starts) while SAM still sees a person where the last pose projects (IoU >= .3) for >= 8 of the next 15 frames
#          and no other rendered person covers that SAM box.
#  jump : pelvis moves > .6 m between consecutive frames.
import sys, json, os, numpy as np
PEN_F = float(os.environ.get('PEN_F', '.12'))
NOFURN = {'floor', 'wall', 'ceiling', 'rug', 'window', 'door', 'curtain', 'picture', 'textile', 'lamp', 'person', 'human_hand', 'human_forearm', 'plant',
          'clock', 'book', 'kitchenware', 'tray', 'display', 'mirror', 'light', 'decor', 'held', 'bin', 'pillow', 'towel', 'clothes', 'bag', 'box', 'toy'}
SEAT = ('seat', 'sofa', 'chair', 'stool', 'bench', 'bed', 'couch', 'armchair')
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
RAD = {0: .12, 3: .13, 6: .13, 9: .14, 12: .07, 15: .09, 1: .08, 2: .08, 4: .06, 5: .06}
SEATOK = {1, 2, 3, 4, 5}   # bones pelvis->hips, pelvis->spine1, hips->knees may rest on / sink into a seat
def body_pts(J, lab=False):
    P = []; LB = []
    ang = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    for j in range(1, 24):
        a, b = J[PAR[j]], J[j]; r = RAD.get(PAR[j], .045); d = b - a; L = np.linalg.norm(d) + 1e-9; u = d / L
        t = np.cross(u, [0, 0, 1.]); t = t / (np.linalg.norm(t) + 1e-9) if np.linalg.norm(t) > 1e-3 else np.array([1., 0, 0]); w = np.cross(u, t)
        for s in np.linspace(0, 1, 4):
            c = a + d * s; P.append(c); LB.append(j)
            for g in ang: P.append(c + r * .7 * (np.cos(g) * t + np.sin(g) * w)); LB.append(j)
    P.append(J[15] + [0, 0, .08]); LB.append(15)
    return (np.array(P), np.isin(np.array(LB), list(SEATOK))) if lab else np.array(P)
def furn(s):
    out = []
    for o in s['objects']:
        c = str(o.get('category', '')).lower()
        if o.get('kind') not in ('static',) or c in NOFURN: continue
        seat = any(k in c for k in SEAT) or any(k in str(o.get('id', '')).lower() for k in SEAT)
        sh = .02
        for p in (o.get('parts') or o.get('boxes') or []):
            if 'center' not in p or 'size' not in p: continue
            hs0 = np.asarray(p['size'], float) / 2; hs = hs0 - np.minimum(sh, .3 * hs0)   # thin parts (stool tops, legs) shrink less
            if np.any(hs <= .005): continue
            R = np.asarray(p.get('R', np.eye(3)), float); C = np.asarray(p['center'], float)
            if np.prod(hs * 2) > 8: continue
            out.append((o['id'], seat, C, R, hs, np.linalg.norm(hs)))
    return out
def inside(P, F, sok=None):
    hit = np.zeros(len(P), bool); who = {}
    for oid, seat, C, R, hs, rr in F:
        if np.min(np.linalg.norm(P - C, axis=1)) > rr: continue
        h = np.all(np.abs((P - C) @ R) < hs, 1)
        if seat and sok is not None: h &= ~sok
        if h.any(): hit |= h; who[oid] = who.get(oid, 0) + int(h.sum())
    return hit, who
def proj_box(J, fr, W=640, H=480):
    T = np.asarray(fr['c2w'], float); K = np.asarray(fr['K'], float)
    q = (J - T[:3, 3]) @ T[:3, :3]; z = q[:, 2]
    if np.median(z) < .2: return None
    u = K[0, 0] * q[:, 0] / np.maximum(z, .05) + K[0, 2]; v = K[1, 1] * q[:, 1] / np.maximum(z, .05) + K[1, 2]
    x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max(); pw, ph = (x1 - x0) * .15, (y1 - y0) * .1
    b = [x0 - pw, y0 - ph, x1 + pw, y1 + ph]
    if b[2] < 0 or b[0] > W or b[3] < 0 or b[1] > H: return None
    return b
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix * iy
    return I / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I + 1e-9)
def runs(fl, mn):
    out = []; st = None
    for i, v in enumerate(list(fl) + [False]):
        if v and st is None: st = i
        if not v and st is not None:
            if i - st >= mn: out.append((st, i - 1))
            st = None
    return out
def main(scp, samdir, outp):
    s = json.load(open(scp)); F = furn(s); fr = s['frames']; n = len(fr); t0 = fr[0]['t']
    P = [o for o in s['objects'] if o.get('category') == 'person' and o.get('poses')]
    sam = {}
    sj = [x for x in os.listdir(samdir) if x.endswith('.json')] if samdir and os.path.isdir(samdir) else []
    if sj:
        for d in json.load(open(os.path.join(samdir, sj[0])))['dets']:
            if d.get('prompt', 'person') == 'person' and d['score'] >= .5 and d['area'] >= 1500: sam.setdefault(d['frame'], []).append(d['box'])
    pbox = {}
    for o in P:
        for k, J in o['poses'].items():
            f = int(k)
            if 0 <= f < n:
                b = proj_box(np.asarray(J, float), fr[f])
                if b: pbox.setdefault(f, []).append((o['id'], b))
    res = dict(scene=scp, n=n, t0=t0, persons=len(P), pen=[], gap=[], vanish=[], jump=[])
    for o in P:
        ks = sorted(int(k) for k in o['poses']); pid = o['id']
        fr_in = np.zeros(n, bool); fracs = np.zeros(n); whos = [None] * n
        for f in ks:
            if not 0 <= f < n: continue
            J = np.asarray(o['poses'][str(f)], float); B, sok = body_pts(J, True); h, who = inside(B, F, sok)
            fracs[f] = h.mean(); fr_in[f] = h.mean() >= PEN_F; whos[f] = who
        for a, b in runs(fr_in, 8):
            ws = {}
            for f in range(a, b + 1):
                for k2, v in (whos[f] or {}).items(): ws[k2] = ws.get(k2, 0) + v
            res['pen'].append(dict(pid=pid, f=[a, b], t=[round(t0 + a / 15, 2), round(t0 + b / 15, 2)], max_frac=round(float(fracs[a:b + 1].max()), 3),
                                   mean_vol_m3=round(float(fracs[a:b + 1].mean() * .07), 4), objs=sorted(ws, key=lambda k: -ws[k])[:3]))
        ks = [f for f in ks if 0 <= f < n]
        for x, y in zip(ks, ks[1:]):
            if y - x - 1 >= 3: res['gap'].append(dict(pid=pid, f=[x + 1, y - 1], t=[round(t0 + (x + 1) / 15, 2), round(t0 + (y - 1) / 15, 2)]))
            pa, pb = np.asarray(o['poses'][str(x)])[0], np.asarray(o['poses'][str(y)])[0]
            if y - x == 1 and np.linalg.norm(pa - pb) > .6: res['jump'].append(dict(pid=pid, f=x, t=round(t0 + x / 15, 2), d=round(float(np.linalg.norm(pa - pb)), 2)))
        # vanish: at each end of a visible run (track end or gap start), does SAM still see a person there?
        ends = [x for x, y in zip(ks, ks[1:]) if y - x - 1 >= 3] + ([ks[-1]] if ks and ks[-1] < n - 9 else [])
        for e in ends:
            lb = proj_box(np.asarray(o['poses'][str(e)], float), fr[e])
            if lb is None or not sam: continue
            seen = 0
            for f in range(e + 1, min(n, e + 16)):
                if str(f) in o['poses']: break
                m = [d for d in sam.get(f, []) if iou(d, lb) >= .3]
                if m and not any(iou(m[0], b2) >= .3 for pid2, b2 in pbox.get(f, []) if pid2 != pid): seen += 1
            if seen >= 8: res['vanish'].append(dict(pid=pid, f=e, t=round(t0 + e / 15, 2), sam_frames=seen))
    if os.environ.get('PDBG'):
        for o in P:
            if os.environ['PDBG'] == 'ALL' or o['id'] in os.environ['PDBG'].split(','):
                fs = [];
                for f in sorted(int(k) for k in o['poses']):
                    if 0 <= f < n:
                        B, sok = body_pts(np.asarray(o['poses'][str(f)], float), True); h, who = inside(B, F, sok); fs.append((f, round(h.mean(), 2), list(who)[:2]))
                print(o['id'], fs[::3])
    json.dump(res, open(outp, 'w'))
    print(outp, len(P), 'pen', len(res['pen']), 'gap', len(res['gap']), 'vanish', len(res['vanish']), 'jump', len(res['jump']))
if __name__ == '__main__': main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '', sys.argv[3])
