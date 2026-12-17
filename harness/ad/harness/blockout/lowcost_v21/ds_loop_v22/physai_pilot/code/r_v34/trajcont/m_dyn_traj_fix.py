

import argparse, json, os, numpy as np
from scipy.signal import savgol_filter as SG, medfilt
a = argparse.ArgumentParser(); a.add_argument('--in', dest='i', required=True); a.add_argument('--key', required=True); a.add_argument('--det', required=True); a.add_argument('--out', required=True); a.add_argument('--maxfill', type=int, default=5); a.add_argument('--minpx', type=float, default=3.); a.add_argument('--maxcorr', type=float, default=.6); a.add_argument('--maxseam', type=float, default=2.5); a.add_argument('--latv', type=float, default=1.5); a.add_argument('--seamcap', type=int, default=60); a.add_argument('--minw', type=float, default=1.3); a.add_argument('--maxlift', type=float, default=.35); a = a.parse_args()
S = json.load(open(a.i)); D = json.load(open(a.det)); F = S['frames']; T = np.array([f['t'] for f in F]); f2i = {int(f['frame']): i for i, f in enumerate(F)}; nom = float(np.median(np.diff(T))); by = {o['id']: o for o in S['objects']}
raw = None; rp = f'raw/{a.key}/objects_raw.json'; log = dict(key=a.key, resample=[], seam=[], smooth=[], z=[], skipped=[])
if os.path.exists(rp) and os.path.exists(f'raw/{a.key}/cams.json'):
    r = json.load(open(rp)); c_ = json.load(open(f'raw/{a.key}/cams.json')); ft = np.array([c.get('src_ts', c['t_us']) for c in c_], np.int64) / 1e6; raw = dict(tk=np.array(r['track']).astype(str), t=np.array(r['t_us'], np.int64) / 1e6, C=np.array(r['center'], float), R=np.array(r['R'], float))
def yaw_of(R): R = np.asarray(R, float); return float(np.arctan2(R[1, 0], R[0, 0]))
def Rz(d): c, s = np.cos(d), np.sin(d); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def wrapr(d): return (d + np.pi) % (2 * np.pi) - np.pi
def srt(o): o['boxes'] = sorted(o['boxes'], key=lambda x: x['frame']); return o['boxes']
def smooth1(y, win):
    n = len(y); w = min(win, n if n % 2 else n - 1)
    if w < 5: return y.copy()
    mw = min(7, w); pad = np.pad(y, mw // 2, mode='edge'); return SG(medfilt(pad, mw)[mw // 2: -(mw // 2)], w, 2)
def taper(fr, flagged, R=8, ramp=4):
    w = np.zeros(len(fr))
    for q in flagged: w = np.maximum(w, np.clip((R + ramp - np.abs(fr - q)) / ramp, 0, 1))
    return w
flags = D['flags']; trk = {t['id']: t for t in D['tracks']}

want = {}
for x in flags:
    if x['src'] == 'ALIAS' or (x['type'] == 'GAP' and x.get('missing', 9) <= a.maxfill): want.setdefault(x['id'], []).append(x)
_G3 = np.stack(np.meshgrid(*[np.linspace(-.42, .42, 6)] * 3, indexing='ij'), -1).reshape(-1, 3)
def _ovl(p, q):
    if np.linalg.norm(np.array(p['center']) - np.array(q['center'])) > (np.linalg.norm(p['size']) + np.linalg.norm(q['size'])) / 2: return False
    pts = (_G3 * np.array(p['size'], float)) @ np.array(p['R'], float).T + np.array(p['center'], float); r = (pts - np.array(q['center'], float)) @ np.array(q['R'], float)
    return bool(np.all(np.abs(r) <= np.array(q['size'], float) / 2, 1).any())
def _trl(o): return 'trailer' in str(o.get('category', '')).lower() or 'trailer' in str((o.get('vehicle_tmpl') or {}).get('template', ''))
def _art(p, q): return _trl(p) != _trl(q) or ('bus' in str(p.get('category', '')).lower() and 'bus' in str(q.get('category', '')).lower())
_veh = {'vehicle', 'car', 'truck', 'bus', 'trailer', 'van'}; partner = []
if raw is not None:
    _dyn = {o['id']: {int(q['frame']): q for q in o['boxes']} for o in S['objects'] if o.get('category') in _veh and o.get('kind') == 'dynamic' and len(o.get('boxes', [])) >= 5}
    for oid in [i for i in want if i in _dyn and trk.get(i, {}).get('raw') is not None]:
        for pid, bp in _dyn.items():
            if pid in want or trk.get(pid, {}).get('raw') is None: continue
            if not _art(by[oid], by[pid]): continue
            if any(_ovl(_dyn[oid][f], bp[f]) for f in set(_dyn[oid]) & set(bp)): want[pid] = []; partner.append(dict(id=pid, of=oid))
log['partner'] = partner
for oid, xs in want.items():
    o = by.get(oid)
    if o is None: continue
    b = srt(o); rt = trk.get(oid, {}).get('raw'); moved = 0; filled = 0; mx = 0.
    if raw is not None and rt is not None:
        m = np.where(raw['tk'] == rt)[0]; m = m[np.argsort(raw['t'][m])]; rt_ = raw['t'][m]; rc = raw['C'][m]; ry = np.unwrap([yaw_of(q) for q in raw['R'][m]])
        if len(m) >= 2:
            for q in b:
                f = int(q['frame'])
                if q.get('backfill') or f >= len(ft) or ft[f] < rt_[0] or ft[f] > rt_[-1]: continue
                near = np.where(np.abs(rt_ - ft[f]) <= .08)[0]
                if not len(near): continue
                j = near[np.argmin(np.linalg.norm(rc[near][:, :2] - np.array(q['center'][:2]), axis=1))]
                d = np.array([np.interp(ft[f], rt_, rc[:, 0]) - rc[j, 0], np.interp(ft[f], rt_, rc[:, 1]) - rc[j, 1]]); dy = float(np.interp(ft[f], rt_, ry) - ry[j])
                if np.linalg.norm(d) < 1e-4 or np.linalg.norm(d) > 3: continue
                q['center'] = [q['center'][0] + float(d[0]), q['center'][1] + float(d[1]), q['center'][2]]; q['R'] = (Rz(dy) @ np.array(q['R'])).tolist(); moved += 1; mx = max(mx, float(np.linalg.norm(d)))
    new = []
    for p, q in zip(b[:-1], b[1:]):
        fp, fq = int(p['frame']), int(q['frame'])
        if 1 < fq - fp <= a.maxfill + 1:
            for f in range(fp + 1, fq):
                s = (f - fp) / (fq - fp); c = (1 - s) * np.array(p['center']) + s * np.array(q['center']); dy = wrapr(yaw_of(q['R']) - yaw_of(p['R'])) * s
                if raw is not None and rt is not None and len(m) >= 2 and rt_[0] <= ft[f] <= rt_[-1]:
                    s2 = (ft[f] - ft[fp]) / max(ft[fq] - ft[fp], 1e-3); line = (1 - s2) * np.array([np.interp(ft[fp], rt_, rc[:, k]) for k in (0, 1)]) + s2 * np.array([np.interp(ft[fq], rt_, rc[:, k]) for k in (0, 1)]); off = np.array([np.interp(ft[f], rt_, rc[:, k]) for k in (0, 1)]) - line; c[:2] += off
                new.append(dict(frame=f, center=c.tolist(), size=p['size'], R=(Rz(dy) @ np.array(p['R'])).tolist(), filled=1)); filled += 1
    o['boxes'] = sorted(b + new, key=lambda x: x['frame'])
    if moved or filled: log['resample'].append(dict(id=oid, moved=moved, filled=filled, max_move=round(mx, 3)))

alias = {}
def res(i):
    while i in alias: i = alias[i]
    return i
for h in sorted(D['handoffs'], key=lambda x: x['f1']):
    if h['e'] < .3: continue
    A, B = res(h['a']), res(h['b'])
    if A == B or A not in by or B not in by: continue
    if not h.get('bf') and h['e'] > a.maxseam: log['skipped'].append(dict(type='seam_big', a=A, b=B, f=h['f1'], e=h['e'])); continue
    bA, bB = srt(by[A]), srt(by[B])
    if not h.get('bf') and max(np.median([q['size'][1] for q in bA]), np.median([q['size'][1] for q in bB])) < a.minw: log['skipped'].append(dict(type='seam_thin', a=A, b=B, f=h['f1'], e=h['e'])); continue
    gA = [q for q in bA if not q.get('backfill')]; gB = [q for q in bB if not q.get('backfill')]
    if len(gA) < 3 or len(gB) < 3: log['skipped'].append(dict(type='seam_short', a=A, b=B)); continue
    fa, fb = int(gA[-1]['frame']), int(gB[0]['frame'])
    if not h.get('bf'):
        k = max(5, int(np.ceil(h['e'] / (a.latv * nom))))
        fa = max(int(gA[2]['frame']), fa - k); fb = min(int(gB[-3]['frame']), fb + k)
    if fb - fa > a.seamcap or fb <= fa: log['skipped'].append(dict(type='seam_span', a=A, b=B, fa=fa, fb=fb)); continue
    ca = {int(q['frame']): q for q in bA}; cb = {int(q['frame']): q for q in bB}
    if fa not in ca or fb not in cb: log['skipped'].append(dict(type='seam_anchor', a=A, b=B)); continue
    def vel(tab, f, sgn):
        k = [q for q in sorted(tab) if 0 < (f - q) * sgn <= 6]
        if not k: return None
        q = k[0] if sgn > 0 else k[-1]; dt = abs(T[f2i[f]] - T[f2i[q]]); return (np.array(tab[f]['center']) - np.array(tab[q]['center'])) * sgn / max(dt, nom)
    pa, pb = np.array(ca[fa]['center'], float), np.array(cb[fb]['center'], float); Ts = T[f2i[fb]] - T[f2i[fa]]; va = vel(ca, fa, 1); vb = vel(cb, fb, -1); ch = (pb - pa) / Ts; va = ch if va is None else va; vb = ch if vb is None else vb
    keep, drop = (A, B) if len(bA) >= len(bB) else (B, A); bK = by[keep]['boxes']; sz = np.median(np.array([q['size'] for q in bK], float), axis=0).tolist(); yA, yB = yaw_of(ca[fa]['R']), yaw_of(cb[fb]['R']); dY = wrapr(yB - yA)
    if abs(dY) > np.radians(45): log['skipped'].append(dict(type='seam_yaw', a=A, b=B, dyaw=float(np.degrees(dY)))); continue
    span = []
    for f in sorted(f2i):
        if not fa <= f <= fb: continue
        s = (T[f2i[f]] - T[f2i[fa]]) / Ts; h00 = 2 * s ** 3 - 3 * s ** 2 + 1; h10 = s ** 3 - 2 * s ** 2 + s; h01 = -2 * s ** 3 + 3 * s ** 2; h11 = s ** 3 - s ** 2
        c = h00 * pa + h10 * Ts * va + h01 * pb + h11 * Ts * vb; c[2] = (1 - s) * pa[2] + s * pb[2]
        hA = np.array(ca[fa]['size'], float)[2]; hB = np.array(cb[fb]['size'], float)[2]; c[2] += ((sz[2] - hA) * (1 - s) + (sz[2] - hB) * s) / 2
        span.append(dict(frame=int(f), center=c.tolist(), size=sz, R=(Rz(dY * s) @ np.array(ca[fa]['R'])).tolist(), seam=1))
    def adj(q): q = dict(q); hq = np.array(q['size'], float)[2]; c = list(q['center']); c[2] += (sz[2] - hq) / 2; q['center'] = c; q['size'] = sz; return q
    out = [adj(q) for q in bA if int(q['frame']) < fa] + span + [adj(q) for q in bB if int(q['frame']) > fb]
    by[keep]['boxes'] = out; S['objects'] = [o for o in S['objects'] if o['id'] != drop]; del by[drop]; alias[drop] = keep
    log['seam'].append(dict(keep=keep, drop=drop, fa=fa, fb=fb, span=len(span), e=h['e'], backfill=bool(h.get('bf'))))

def fr_of(b): return np.array([int(q['frame']) for q in b])
tg = {}; zg = {}; yg = {}
for x in flags:
    oid = res(x.get('id', ''))
    if oid not in by: continue
    if x['type'] in ('TELEPORT', 'REVERSE') and x['src'] in ('GT', 'POST', 'NORAW') and ((x.get('px') or 0) >= a.minpx or x.get('level') == 2): tg.setdefault(oid, []).append(x['f1'])
    if x['type'] in ('YAW', 'FLIP') and x['src'] in ('GT', 'POST'): yg.setdefault(oid, []).append(x['f1'])
    if x['type'] == 'ZJUMP': zg.setdefault(oid, []).append(x['f1'])
for oid in set(tg) | set(yg) | set(zg):
    b = srt(by[oid])
    if len(b) < 9: log['skipped'].append(dict(type='short', id=oid, n=len(b))); continue
    fr = fr_of(b); C = np.array([q['center'] for q in b], float); ent = dict(id=oid)
    if oid in tg:
        tgt = C.copy(); tgt[:, 0] = smooth1(C[:, 0], 15); tgt[:, 1] = smooth1(C[:, 1], 15); w = taper(fr, tg[oid]); dlt = (tgt - C)[:, :2] * w[:, None]; mx = float(np.linalg.norm(dlt, axis=1).max())
        if mx > a.maxcorr: log['skipped'].append(dict(type='smooth_big', id=oid, max=round(mx, 2), f=tg[oid][:6]))
        else:
            for q, d_ in zip(b, dlt):
                if np.abs(d_).max() > 1e-5: q['center'] = [q['center'][0] + float(d_[0]), q['center'][1] + float(d_[1]), q['center'][2]]
            ent.update(xy_n=int((w > 0).sum()), xy_max=round(mx, 3))
    if oid in yg:
        y = np.unwrap([yaw_of(q['R']) for q in b]); tgt = smooth1(y, 15); w = taper(fr, yg[oid]); dy = (tgt - y) * w
        for q, d_ in zip(b, dy):
            if abs(d_) > 1e-5: q['R'] = (Rz(float(d_)) @ np.array(q['R'])).tolist()
        ent.update(yaw_n=int((w > 0).sum()), yaw_max=round(float(np.degrees(np.abs(dy).max())), 2))
    if oid in zg:
        z = np.array([q['center'][2] for q in b]); w = taper(fr, zg[oid]); dz = (smooth1(z, 15) - z) * w
        for q, d_ in zip(b, dz):
            if abs(d_) > 1e-5: q['center'] = [q['center'][0], q['center'][1], q['center'][2] + float(d_)]
        ent.update(z_n=int((w > 0).sum()), z_max=round(float(np.abs(dz).max()), 3))
    if len(ent) > 1: log['smooth'].append(ent)

try:
    import shapely
    from shapely import STRtree
    GC = {'road', 'terrain', 'sidewalk', 'curb'}; G = []; Zg = []
    for o in S['objects']:
        if o.get('category') in GC and o.get('poly') and len(o['poly']) >= 3:
            p = np.array(o['poly'], float); G.append(shapely.make_valid(shapely.Polygon(p[:, :2]))); Zg.append(p[:, 2].mean())
    Zg = np.array(Zg); Tg = STRtree(G) if G else None
    def ground(c):
        g = np.full(len(c), np.nan)
        if Tg is None: return g
        i, j = Tg.query(shapely.points(c[:, :2]), predicate='within'); np.fmax.at(g, i, Zg[j]); return g
    S0 = {o['id']: {int(q['frame']): q for q in o.get('boxes', [])} for o in json.load(open(a.i))['objects'] if o.get('boxes')}; S0_merged = {}
    for d_, k_ in alias.items(): S0_merged.setdefault(res(k_), []).append(d_)
    for oid in {x['keep'] if x['keep'] in by else res(x['keep']) for x in log['seam']} | {x['id'] for x in log['smooth'] if 'z_n' in x and x['id'] in by}:
        b = srt(by[oid]); C = np.array([q['center'] for q in b], float); h = np.array([q['size'][2] for q in b], float); g = ground(C); gap = C[:, 2] - h / 2 - g; lim = np.full(len(b), -.15)
        for i, q in enumerate(b):
            o0 = S0.get(oid, {}).get(int(q['frame']))
            for d_ in S0_merged.get(oid, []): o0 = o0 or S0.get(d_, {}).get(int(q['frame']))
            if o0 is not None and not q.get('seam') and not o0.get('backfill'):
                g0 = C[i, 2]; was = o0['center'][2] - o0['size'][2] / 2 - g[i]
                if np.isfinite(was): lim[i] = min(lim[i], was)
        need = np.where(np.isfinite(gap), lim - gap, 0.); big = need > a.maxlift
        if big.any(): log['skipped'].append(dict(type='lift_big', id=oid, n=int(big.sum()), max=round(float(need.max()), 2)))
        lift = np.where(big, 0., np.clip(need, 0, None))
        if lift.max() < 1e-3: continue
        from scipy.ndimage import maximum_filter1d, uniform_filter1d
        lf = uniform_filter1d(maximum_filter1d(lift, 7, mode='nearest'), 7, mode='nearest')
        for q, d_ in zip(b, lf): q['center'] = [q['center'][0], q['center'][1], q['center'][2] + float(d_)]
        log['z'].append(dict(id=oid, floor_lift_max=round(float(lift.max()), 3), n=int((lift > 1e-3).sum())))
except ImportError: log['skipped'].append(dict(type='no_shapely'))
os.makedirs(a.out, exist_ok=True); json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/fix_log.json', 'w'), indent=0)
print(a.key, 'resample', len(log['resample']), 'seam', len(log['seam']), 'smooth', len(log['smooth']), 'skipped', [x['type'] for x in log['skipped']])
