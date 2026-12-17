

import argparse, json, os, numpy as np
VEH = {'vehicle', 'car', 'truck', 'bus', 'trailer', 'van', 'motorcycle', 'bicycle', 'rider', 'cyclist', 'motorcyclist', 'bike', 'scooter', 'other_vehicle', 'automobile', 'heavy_truck'}
PPL = {'person', 'pedestrian', 'human', 'people'}
RAW_V = {'automobile', 'bus', 'heavy_truck', 'trailer', 'other_vehicle'}
CFG = {'veh': dict(tele=.30, tele2=1.0, vmax=45., yaw=10., yaw2=30., crab=30., size=.30, z=.30, ctx=5), 'ppl': dict(tele=.40, tele2=1.0, vmax=12., yaw=60., yaw2=120., crab=999., size=.60, z=.40, ctx=5)}
def klass(cat):
    c = str(cat).lower()
    if c in PPL or 'person' in c or 'pedestrian' in c: return 'ppl'
    if c in VEH: return 'veh'
    return None
def yaw_of(R):
    R = np.asarray(R, float); return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
def wrap(d): return (np.asarray(d) + 180.) % 360. - 180.
def ctx_vel(t, c, i, W):

    idx = [k for k in range(max(1, i - W - 1), min(len(t), i + W + 2)) if abs(k - i) > 1 and t[k] > t[k - 1]]
    if len(idx) < 2: idx = [k for k in range(max(1, i - W - 1), min(len(t), i + W + 2)) if k != i and t[k] > t[k - 1]]
    if not idx: return None
    return np.median((c[idx] - c[np.array(idx) - 1]) / (t[idx] - t[np.array(idx) - 1])[:, None], axis=0)
def scan_track(t, c, s, y, fr, kl, nominal_dt):

    P = CFG[kl]; out = []; n = len(t)
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        if dt <= 0: out.append(dict(type='TIME', f0=int(fr[i - 1]), f1=int(fr[i]), e=0.)); continue
        d = c[i] - c[i - 1]; v0 = ctx_vel(t, c, i, P['ctx']); gap = int(round(dt / nominal_dt)) - 1; base = dict(f0=int(fr[i - 1]), f1=int(fr[i]), dt=round(float(dt), 3))
        if gap >= 1: out.append(dict(base, type='GAP', e=round(float(np.linalg.norm(d[:2])), 2), missing=gap))
        if v0 is not None:
            r = d[:2] - v0[:2] * dt; e = float(np.linalg.norm(r)); sp = float(np.linalg.norm(v0[:2])); thr = P['tele'] * max(1., dt / nominal_dt)
            if e >= thr: out.append(dict(base, type='TELEPORT', e=round(e, 3), v_ctx=round(sp, 2), v_step=round(float(np.linalg.norm(d[:2]) / dt), 2), level=2 if e >= P['tele2'] else 1, r=[round(float(x), 3) for x in r]))
            if sp >= 2 and d[:2] @ v0[:2] < -.1 * sp: out.append(dict(base, type='REVERSE', e=round(float(-d[:2] @ v0[:2] / sp), 3), v_ctx=round(sp, 2)))
            dz = float(d[2] - v0[2] * dt)
            if abs(dz) >= P['z']: out.append(dict(base, type='ZJUMP', e=round(abs(dz), 3)))
        vs = float(np.linalg.norm(d[:2]) / dt)
        if vs > P['vmax']: out.append(dict(base, type='SPEED', e=round(vs, 1)))
        dy = float(wrap(y[i] - y[i - 1]))
        if abs(dy) >= 150: out.append(dict(base, type='FLIP', e=round(abs(dy), 1)))
        elif abs(dy) >= P['yaw'] * max(1., dt / nominal_dt): out.append(dict(base, type='YAW', e=round(abs(dy), 1), level=2 if abs(dy) >= P['yaw2'] else 1))
        ds = np.abs(s[i] - s[i - 1]); rel = ds / np.maximum(s[i - 1], .1)
        if ((ds >= P['size']) & (rel >= .15)).any(): out.append(dict(base, type='SIZE', e=round(float(ds.max()), 2)))
    if kl == 'veh' and n >= 8:
        run = []
        for i in range(4, n - 4):
            d = c[i + 4] - c[i - 4]; dtt = t[i + 4] - t[i - 4]
            if dtt <= 0 or np.linalg.norm(d[:2]) / dtt < 3: run.append(None); continue
            m = np.degrees(np.arctan2(d[1], d[0])); da = abs(float(wrap(m - y[i]))); run.append(min(da, 180 - da))
        i = 0
        while i < len(run):
            if run[i] is not None and run[i] >= P['crab']:
                j = i
                while j + 1 < len(run) and run[j + 1] is not None and run[j + 1] >= P['crab']: j += 1
                if j - i >= 4: out.append(dict(type='CRAB', f0=int(fr[i + 4]), f1=int(fr[j + 4]), e=round(float(np.nanmax([x for x in run[i:j + 1]])), 1)))
                i = j + 1
            else: i += 1
    return out
def load_raw(key, F):
    p = f'raw/{key}/objects_raw.json'
    if not os.path.exists(p): return None
    r = json.load(open(p)); return dict(tk=np.array(r['track']), tus=np.array(r['t_us'], np.int64), C=np.array(r['center'], float), Z=np.array(r['size'], float), R=np.array(r['R'], float), cl=np.array(r['cls']))
def main():
    a = argparse.ArgumentParser(); a.add_argument('--scene', required=True); a.add_argument('--key', required=True); a.add_argument('--out', required=True); a.add_argument('--line', default=''); a = a.parse_args()
    S = json.load(open(a.scene)); F = S['frames']; T = np.array([f['t'] for f in F], float); nom = float(np.median(np.diff(T))); Kc = {int(f['frame']): np.array(f['K']) for f in F}; C2W = {int(f['frame']): np.array(f['c2w']) for f in F}; W, H = S['width'], S['height']; f2i = {int(f['frame']): i for i, f in enumerate(F)}
    raw = load_raw(a.key, F); cams = None; ft = None
    if raw is not None and os.path.exists(f'raw/{a.key}/cams.json'):
        cams = json.load(open(f'raw/{a.key}/cams.json')); ft = np.array([c.get('src_ts', c['t_us']) for c in cams], np.int64)
    def proj(p, f):
        w = np.linalg.inv(C2W[f]); P = w[:3, :3] @ np.asarray(p) + w[:3, 3]
        if P[2] < 1: return None, P[2]
        Kk = Kc[f]; return np.array([Kk[0, 0] * P[0] / P[2] + Kk[0, 2], Kk[1, 1] * P[1] / P[2] + Kk[1, 2]]), float(P[2])
    def boxarea(c, sz, R, f):
        w = np.linalg.inv(C2W[f]); o = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.asarray(sz) / 2; X = (np.asarray(R) @ o.T).T + np.asarray(c); P = (w[:3, :3] @ X.T).T + w[:3, 3]
        if P[:, 2].min() < 1: return 0.
        Kk = Kc[f]; u = Kk[0, 0] * P[:, 0] / P[:, 2] + Kk[0, 2]; v = Kk[1, 1] * P[:, 1] / P[:, 2] + Kk[1, 2]
        return max(0., min(u.max(), W) - max(u.min(), 0)) * max(0., min(v.max(), H) - max(v.min(), 0))

    rawflags = []; rawtr = {}
    if raw is not None:
        Vm = np.isin(raw['cl'], list(RAW_V)) | np.array([klass(x) is not None for x in raw['cl']])
        tus0 = raw['tus'].min()
        for tr in np.unique(raw['tk'][Vm]):
            m = np.where((raw['tk'] == tr) & Vm)[0]; m = m[np.argsort(raw['tus'][m])]
            if len(m) < 3: continue
            t = raw['tus'][m] / 1e6; rawtr[tr] = dict(t=t, c=raw['C'][m], s=raw['Z'][m], y=np.array([yaw_of(q) for q in raw['R'][m]]), cl=str(raw['cl'][m[0]]))
            nom_raw = float(np.median(np.diff(t))) if len(t) > 2 else nom
            kl = klass(rawtr[tr]['cl']) or 'veh'
            if ft is not None:
                fx = np.array([int(np.argmin(np.abs(ft - q))) for q in raw['tus'][m]])
            else: fx = np.arange(len(m))
            for fl in scan_track(t, raw['C'][m], raw['Z'][m], rawtr[tr]['y'], fx, kl, nom_raw): fl['track'] = str(tr); fl['cls'] = rawtr[tr]['cl']; rawflags.append(fl)
    objs = [o for o in S['objects'] if o.get('boxes') and (o.get('kind') == 'dynamic' or klass(o.get('category')) is not None) and klass(o.get('category')) is not None and len(o['boxes']) >= 2]
    flags = []; tracks = []
    for o in objs:
        b = sorted(o['boxes'], key=lambda x: x['frame']); fr = np.array([int(x['frame']) for x in b]); keep = [i for i, f in enumerate(fr) if f in f2i]; b = [b[i] for i in keep]; fr = fr[keep]
        if len(b) < 2: continue
        t = T[[f2i[f] for f in fr]]; c = np.array([x['center'] for x in b], float); s = np.array([x['size'] for x in b], float); y = np.array([yaw_of(x['R']) for x in b]); kl = klass(o['category'])

        rt = None; rsrc = {}
        if raw is not None and ft is not None:
            vote = {}
            for x, f in zip(b, fr):
                if x.get('backfill') or f >= len(ft): continue
                q = np.where(np.abs(raw['tus'] - ft[f]) <= 60000)[0]
                if not len(q): continue
                d = np.linalg.norm(raw['C'][q][:, :2] - np.array(x['center'][:2]), axis=1); j = int(np.argmin(d))
                if d[j] < 1.5: vote[raw['tk'][q[j]]] = vote.get(raw['tk'][q[j]], 0) + 1
            if vote: rt = max(vote, key=vote.get)
        tracks.append(dict(id=o['id'], cat=o['category'], kl=kl, n=len(b), f0=int(fr[0]), f1=int(fr[-1]), raw=str(rt) if rt is not None else None, n_bf=sum(1 for x in b if x.get('backfill'))))
        bf = {int(x['frame']) for x in b if x.get('backfill')}
        for fl in scan_track(t, c, s, y, fr, kl, nom):
            fl.update(id=o['id'], cat=o['category'], kl=kl, t=round(float(T[f2i[fl['f1']]]), 2)); f0, f1 = fl['f0'], fl['f1']
            if fl['type'] == 'CRAB': touch = any(f in bf for f in range(f0, f1 + 1))
            else: touch = f0 in bf or f1 in bf
            src = None
            if touch: src = 'BACKFILL'
            elif rt is None or rt not in rawtr: src = 'NORAW'
            else:
                R_ = rawtr[rt]; tf0 = ft[f0] / 1e6 if ft is not None and f0 < len(ft) else None; tf1 = ft[f1] / 1e6 if ft is not None and f1 < len(ft) else None; ty = fl['type']
                if tf0 is None or tf1 is None or tf0 < R_['t'][0] - .06 or tf1 > R_['t'][-1] + .06: src = 'NORAW'
                elif ty == 'CRAB': src = 'NA'
                elif ty == 'GAP': src = 'GT' if (np.searchsorted(R_['t'], tf1 - .03) - np.searchsorted(R_['t'], tf0 + .03)) <= 0 else 'POST'
                else:
                    tt = R_['t']; ci = lambda q, k: np.interp(q, tt, R_['c'][:, k]); i0 = np.argmin(np.abs(tt - tf0)); i1 = np.argmin(np.abs(tt - tf1))
                    if ty in ('TELEPORT', 'REVERSE', 'SPEED'):

                        c0 = c[np.searchsorted(fr, f0)]; c1 = c[np.searchsorted(fr, f1)]; ds_ = (c1 - c0)[:2]; dt_ = float(tf1 - tf0)
                        dI = np.array([ci(tf1, 0) - ci(tf0, 0), ci(tf1, 1) - ci(tf0, 1)]); dN = (R_['c'][i1] - R_['c'][i0])[:2]; kk = np.arange(max(0, i1 - 6), min(len(tt), i1 + 7)); kk = kk[(kk > 0) & (np.abs(kk - i1) > 1)]; kk = kk[tt[kk] > tt[kk - 1]]
                        vc = np.median((R_['c'][kk] - R_['c'][kk - 1])[:, :2] / (tt[kk] - tt[kk - 1])[:, None], axis=0) if len(kk) else np.zeros(2)
                        eI = float(np.linalg.norm(dI - vc * dt_)); offI = float(np.linalg.norm(ds_ - dI)); offN = float(np.linalg.norm(ds_ - dN)); fl.update(e_raw=round(eI, 3), d_off=round(offN, 3))
                        lim = .5 * max(fl.get('e', 0) if ty != 'SPEED' else 0, CFG[kl]['tele'])
                        if offN < lim and offI >= lim and eI < lim: src = 'ALIAS'
                        elif eI >= lim or (offI < lim): src = 'GT'
                        else: src = 'POST'
                    elif ty == 'ZJUMP':
                        off = abs(float((c[np.searchsorted(fr, f1)] - c[np.searchsorted(fr, f0)])[2] - (R_['c'][i1] - R_['c'][i0])[2])); fl['d_off'] = round(off, 3); src = 'POST' if off >= .5 * fl['e'] else 'GT'
                    elif ty in ('YAW', 'FLIP'):
                        er = abs(float(wrap(R_['y'][i1] - R_['y'][i0]))); src = 'GT' if er >= .6 * fl['e'] else 'POST'; fl['e_raw'] = round(er, 1)
                    elif ty == 'SIZE':
                        er = float(np.abs(R_['s'][i1] - R_['s'][i0]).max()); src = 'GT' if er >= .6 * fl['e'] else 'POST'; fl['e_raw'] = round(er, 2)
                    else: src = 'NA'
            fl['src'] = src

            ib = np.searchsorted(fr, f1)
            if fl['type'] in ('TELEPORT', 'REVERSE') and ib < len(b):
                p, dep = proj(c[ib], f1); r_ = np.array(fl.get('r', [0, 0]) + [0.]); p2, _ = proj(c[ib] - r_, f1)
                fl['depth'] = round(dep, 1)
                if p is not None and p2 is not None and -50 <= p[0] <= W + 50 and -50 <= p[1] <= H + 50: fl['px'] = round(float(np.linalg.norm(p - p2)), 1)
                else: fl['px'] = 0.
            flags.append(fl)

    ends = []
    for o in objs:
        b = sorted(o['boxes'], key=lambda x: x['frame']); b = [x for x in b if int(x['frame']) in f2i]
        if len(b) < 2: continue
        ends.append((o, b))
    hand = []; pops = []
    for oa, ba in ends:
        ka = klass(oa['category']); fa = int(ba[-1]['frame']); best = None
        ca = np.array([x['center'] for x in ba[-6:]], float); ta = np.array([T[f2i[int(x['frame'])]] for x in ba[-6:]]); va = (ca[-1] - ca[0]) / max(ta[-1] - ta[0], .05); ya = yaw_of(ba[-1]['R']); sa = np.array(ba[-1]['size'], float)
        for ob, bb in ends:
            if ob is oa or klass(ob['category']) != ka: continue
            fb = int(bb[0]['frame']); dtf = T[f2i[fb]] - T[f2i[fa]]
            if not (-.3 <= dtf <= 1.0): continue
            cb = np.array(bb[0]['center'], float); pred = ca[-1] + va * dtf; e = float(np.linalg.norm((cb - pred)[:2])); yb = yaw_of(bb[0]['R']); dy = abs(float(wrap(yb - ya))); dy = min(dy, 180 - dy) if np.linalg.norm(va[:2]) < 2 else dy; sb = np.array(bb[0]['size'], float); dsz = np.abs(sb - sa)
            cb1 = np.array([x['center'] for x in bb[:6]], float); tb = np.array([T[f2i[int(x['frame'])]] for x in bb[:6]]); vb = (cb1[-1] - cb1[0]) / max(tb[-1] - tb[0], .05); dv = float(np.linalg.norm((vb - va)[:2]))
            lim = 6. if ka == 'veh' else 2.5
            if e < lim and dy < 40 and dv < max(5., .5 * np.linalg.norm(va[:2])) and dsz[0] < .5 * max(sa[0], sb[0]) and (best is None or e < best['e']):
                best = dict(type='HANDOFF', a=oa['id'], b=ob['id'], cat=oa['category'], kl=ka, f0=fa, f1=fb, t=round(float(T[f2i[fb]]), 2), dt=round(float(dtf), 3), e=round(e, 3), dyaw=round(dy, 1), dsize=round(float(dsz.max()), 2), dv=round(dv, 2), bf=bool(ba[-1].get('backfill') or bb[0].get('backfill')))
                p, dep = proj(cb, fb); p2, _ = proj(pred, fb)
                best['depth'] = round(dep, 1); best['px'] = round(float(np.linalg.norm(p - p2)), 1) if p is not None and p2 is not None and -50 <= p[0] <= W + 50 and -50 <= p[1] <= H + 50 else 0.
        if best: hand.append(best)
    hb = {h['b'] for h in hand}; ha = {h['a'] for h in hand}; nF = len(F)
    for o, b in ends:
        for side, x in (('start', b[0]), ('end', b[-1])):
            f = int(x['frame'])
            if (side == 'start' and (f <= 1 or o['id'] in hb)) or (side == 'end' and (f >= nF - 2 or o['id'] in ha)): continue
            ar = boxarea(x['center'], x['size'], x['R'], f)
            if ar < 3000: continue
            pp, dep = proj(x['center'], f)
            if pp is None or not (40 < pp[0] < W - 40) : continue
            pops.append(dict(type='POP', side=side, id=o['id'], cat=o['category'], kl=klass(o['category']), f=f, t=round(float(T[f2i[f]]), 2), area=int(ar), depth=round(dep, 1), bf=bool(x.get('backfill'))))
    res = dict(key=a.key, line=a.line, scene=a.scene, n_tracks=len(tracks), flags=flags, handoffs=hand, pops=pops, rawflags=rawflags, tracks=tracks, nom_dt=nom)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); json.dump(res, open(a.out, 'w'))
    c = {}
    for fl in flags: c[fl['type'] + ':' + str(fl['src'])] = c.get(fl['type'] + ':' + str(fl['src']), 0) + 1
    print(a.key, a.line, 'tracks', len(tracks), c, 'handoff', len(hand), 'jump>=.5', sum(h['e'] >= .5 for h in hand), 'pop', len(pops), 'raw', len(rawflags))
if __name__ == '__main__': main()
