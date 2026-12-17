import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
# pd43.py (R8 r2 = pd42 + guards: (a) W411 'front' needs hidden body points >= 80% inside the UNDILATED SAM mask of a det with score >= .6; (b) person box >= 50% inside the projection of a TV / monitor / screen / display -> not judged (people on screens).  pd42 = d41 pd41.py + image size from scene: set_size(W,H); EgoBody 960x540) SCENE SAMDIR OUT.json : d41 person-layer detectors, complementing d40 W401 (volume overlap). Library for pfix41.py.
#  W411 occ : occlusion order vs photo.  Body capsule samples projected into the photo; per sample: furniture part on the camera ray before it
#             (render hides it) / behind it within 2 m (render shows person in front of furniture).  Matched SAM person mask = best IoU with the
#             projected box (>=.3, or SAM box >=70% inside it), chest/neck/head samples >=40% inside the dilated mask (same person).
#             'front' (rendered too deep): >=12% of in-image samples hidden by furniture/wall/door in render, >=60% of those inside the photo mask.
#             'behind' (rendered too near): >=30% of in-image leg samples visible in render with furniture behind, >=75% of those outside the mask.
#             Event: >=60% of judged frames flagged in a 15-frame window and >=8 flagged frames.
#  W412 sit  : sitting = pelvis 0.25..0.8 m above floor, thighs near-horizontal, pelvis within .6 m of furniture (seat preferred).  Run >= 15 frames.
#             drift if horizontal pelvis range (max distance from run median) > .15 m or pelvis height std > .04 m.
#  W413 own  : the wearer's own legs drawn as a person: camera looking down (forward z < -.4), the matched SAM person box (IoU >= .2 or >= 60%
#             inside the image-clipped projected box) touches the bottom/left/right edge and starts low (top >= 200) and covers < 30% of the rendered chest/neck/head samples; or (camera looking down and) the pelvis within .3 m horizontally
#             of the camera.  Run >= 5 frames.
#  W414 dup  : two rendered persons whose projected boxes overlap (IoU >= .5) while at most one SAM person box matches them (IoU >= .3), >= 8 frames.
#  few       : 90th pct of SAM persons per frame (score >= .5, area >= 1500) <= 2.
import sys, json, os, numpy as np
sys.path.insert(0, (V2B_HV + '/help9/d40')); import pdet40 as D
LEG = {1, 2, 4, 5, 7, 8, 10, 11}; CHEST = {9, 12, 13, 14, 15}
OCCW = {'wall', 'door'}
def floor_z(s):
    for o in s['objects']:
        if o.get('category') == 'floor' and o.get('poly'): return float(np.median([p[2] for p in o['poly']]))
    return None
def furn_parts(s, walls=False):
    out = []
    for o in s['objects']:
        c = str(o.get('category', '')).lower()
        if walls and c in OCCW and o.get('kind') in ('static', 'stuff'): pass
        elif o.get('kind') != 'static' or c in D.NOFURN: continue
        seat = any(k in c for k in D.SEAT) or any(k in str(o.get('id', '')).lower() for k in D.SEAT)
        for p in (o.get('parts') or o.get('boxes') or []):
            if 'center' not in p or 'size' not in p: continue
            hs = np.asarray(p['size'], float) / 2
            if (np.prod(hs * 2) > 8 and c not in OCCW) or np.any(hs <= .005): continue
            out.append((o['id'], c, seat, np.asarray(p['center'], float), np.asarray(p.get('R', np.eye(3)), float), hs))
    return out
def seg_hit(A, B, C, R, hs):
    a = (A - C) @ R; b = (B - C) @ R; d = b - a; t0 = np.zeros(len(A)); t1 = np.ones(len(A))
    with np.errstate(divide='ignore', invalid='ignore'):
        for i in range(3):
            u = (-hs[i] - a[:, i]) / d[:, i]; v = (hs[i] - a[:, i]) / d[:, i]
            lo = np.minimum(u, v); hi = np.maximum(u, v); par = np.abs(d[:, i]) < 1e-9; inn = np.abs(a[:, i]) <= hs[i]
            lo = np.where(par, np.where(inn, -np.inf, np.inf), lo); hi = np.where(par, np.where(inn, np.inf, -np.inf), hi)
            t0 = np.maximum(t0, lo); t1 = np.minimum(t1, hi)
    return t0 <= t1
LBL = np.array(sum([[j] * 28 for j in range(1, 24)], []) + [15])
def load_sam(samdir):
    sam = {}; M = None
    sj = [x for x in os.listdir(samdir) if x.endswith('.json')] if samdir and os.path.isdir(samdir) else []
    if sj:
        for d in json.load(open(os.path.join(samdir, sj[0])))['dets']:
            if d.get('prompt', 'person') == 'person' and d['score'] >= .4 and d['area'] >= 300: sam.setdefault(d['frame'], []).append(d)
        M = np.load(os.path.join(samdir, sj[0][:-5] + '.npz'))['m']
    return sam, M
IW, IH = 640, 480
def set_size(W, H):
    global IW, IH
    IW, IH = int(W), int(H); D.proj_box.__defaults__ = (IW, IH)
SCREENS = []   # (corners 8x3) of tv / monitor / screen / display pieces, set by set_screens(scene)
def set_screens(sc):
    SCREENS.clear(); S8 = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
    for o in sc["objects"]:
        t = (str(o.get("category", "")) + " " + str(o.get("id", ""))).lower()
        if not any(w in t for w in ("tv", "monitor", "screen", "display", "television")): continue
        for b in (o.get("parts") or o.get("boxes") or []):
            if "center" in b and b.get("frame", -1) in (-1, None):
                R = np.asarray(b.get("R") or np.eye(3), float); SCREENS.append(np.asarray(b["center"], float) + (S8 * np.abs(np.asarray(b["size"], float))) @ R.T)
def on_screen(bx, fr):
    for C in SCREENS:
        u, v, ok = proj(C, fr)
        if ok.sum() < 4: continue
        sb = [u[ok].min(), v[ok].min(), u[ok].max(), v[ok].max()]
        if ioa(bx, sb) >= .5: return True
    return False
class Masks:
    def __init__(s, M): s.M = M; s.c = {}
    def __call__(s, row):
        if row not in s.c:
            if len(s.c) > 300: s.c.clear()
            m = np.unpackbits(s.M[row]).reshape(IH, IW).astype(bool); o = m.copy()
            for dx in (-4, 0, 4):
                for dy in (-4, 0, 4): o |= np.roll(np.roll(m, dx, 1), dy, 0)
            s.c[row] = o
        return s.c[row]
def ioa(a, b):  # fraction of a inside b
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-9)
def proj(B, fr):
    T = np.asarray(fr['c2w'], float); K = np.asarray(fr['K'], float); q = (B - T[:3, 3]) @ T[:3, :3]; z = q[:, 2]
    u = K[0, 0] * q[:, 0] / np.maximum(z, .05) + K[0, 2]; v = K[1, 1] * q[:, 1] / np.maximum(z, .05) + K[1, 2]
    return u, v, (z > .2) & (u >= 0) & (u < IW) & (v >= 0) & (v < IH)
def occ_frame(J, fr, dets, MK, F):
    """returns None (not judged) or dict(front=bool, behind=bool, hid_frac, ...)"""
    bx = D.proj_box(J, fr)
    if bx is None or not dets: return None
    m = max(dets, key=lambda d: D.iou(d['box'], bx))
    if D.iou(m['box'], bx) < .3 and ioa(m['box'], bx) < .7: return None
    if on_screen(bx, fr): return None   # R8 (b)
    B, _ = D.body_pts(J, True); u, v, ok = proj(B, fr)
    if ok.sum() < 30: return None
    mk = MK(m['row']); inm = np.zeros(len(B), bool); inm[ok] = mk[v[ok].astype(int), u[ok].astype(int)]
    ch = ok & np.isin(LBL, list(CHEST))
    if ch.sum() < 5 or inm[ch].mean() < .4: return None
    c = np.asarray(fr['c2w'], float)[:3, 3]; ray = B - c; ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    A0 = np.tile(c, (len(B), 1)); A1 = B - ray * .04; E1 = B + ray * .04; E2 = B + ray * 2.0
    hid = np.zeros(len(B), bool); beh = np.zeros(len(B), bool); who = {}
    lo = np.minimum(c, B.min(0)) - .1; hi = np.maximum(c, E2.max(0)) + .1
    for oid, cat, seat, C, R, hs in F:
        rr = np.linalg.norm(hs)
        if np.any(C + rr < lo) or np.any(C - rr > hi): continue
        h = seg_hit(A0[ok], A1[ok], C, R, hs)
        if h.any(): hid[np.nonzero(ok)[0][h]] = True; who[oid] = who.get(oid, 0) + int(h.sum())
        if cat not in OCCW: beh[ok] |= seg_hit(E1[ok], E2[ok], C, R, hs)
    nok = ok.sum(); legs = ok & np.isin(LBL, list(LEG)); lv = legs & ~hid & beh
    raw = np.unpackbits(MK.M[m['row']]).reshape(IH, IW).astype(bool) if hasattr(MK, 'M') else None   # R8 (a): undilated mask
    inr = np.zeros(len(B), bool)
    if raw is not None: inr[ok] = raw[v[ok].astype(int), u[ok].astype(int)]
    front = bool(hid.sum() >= .12 * nok and inm[hid].mean() >= .6 and m.get('score', 1) >= .6 and (raw is None or inr[hid].mean() >= float(os.environ.get("W411A", ".8"))))
    behind = bool(legs.sum() >= 20 and lv.sum() >= .3 * legs.sum() and (~inm[lv]).mean() >= .75)
    return dict(front=front, behind=behind, occl=sorted(who, key=lambda k: -who[k])[:2], hid=round(float(hid.sum() / nok), 2), sam=m['row'])
def runs_win(flag, judged, mn=8):
    k = np.ones(15); rf = np.convolve(flag.astype(float), k, 'same'); rj = np.convolve(judged.astype(float), k, 'same')
    on = (rj >= 4) & (rf >= .6 * np.maximum(rj, 1)) & (np.convolve(flag.astype(float), np.ones(5), 'same') > 0)
    return [(a, b) for a, b in D.runs(on, 1) if flag[a:b + 1].sum() >= mn]
def sit_info(J, fz, F):
    hz = J[0, 2] - fz; th = [J[k] - J[h] for h, k in ((1, 4), (2, 5))]
    if not (.25 <= hz <= .8 and all(abs(v[2]) < .6 * np.linalg.norm(v) for v in th)): return None
    near = None; top = None
    for oid, cat, seat, C, R, hs in F:
        q = (J[0] - C) @ R
        if np.all(np.abs(q[:2]) < hs[:2] + .6) and abs(q[2]) < hs[2] + .6:
            if seat and np.all(np.abs(q[:2]) < hs[:2] + .05):
                t = C[2] + np.abs(R[2]) @ hs
                if .2 < t - fz < .8 and (top is None or t > top): top = t; near = oid
            near = near or oid
    return (near, top) if near else None
def analyze(s, sam, M, only=None):
    Fo = furn_parts(s); Fw = furn_parts(s, walls=True); fr = s['frames']; n = len(fr); t0 = fr[0]['t']; fz = floor_z(s); MK = Masks(M) if M is not None else None
    P = [o for o in s['objects'] if o.get('category') == 'person' and o.get('poses')]
    if fz is None:
        az = [np.asarray(J, float)[[7, 8], 2].min() for o in P for J in o['poses'].values()]; fz = float(np.percentile(az, 5)) if az else -1.
    cnt = [sum(1 for d in sam.get(f, []) if d['score'] >= .5 and d['area'] >= 1500) for f in range(n)]
    res = dict(n=n, t0=t0, persons=len(P), floor=fz, sam_p90=float(np.percentile(cnt, 90)), few=bool(np.percentile(cnt, 90) <= 2), occ=[], sit=[], own=[], dup=[])
    boxes = {}
    for o in P:
        pid = o['id']; ks = sorted(int(k) for k in o['poses'] if 0 <= int(k) < n)
        for f in ks:
            b = D.proj_box(np.asarray(o['poses'][str(f)], float), fr[f])
            if b: boxes.setdefault(f, {})[pid] = b
        if only and pid not in only: continue
        ff = np.zeros(n, bool); fb = np.zeros(n, bool); jd = np.zeros(n, bool); fo = np.zeros(n, bool); occl = {}
        sitf = np.zeros(n, bool); pel = np.full((n, 3), np.nan); st = [None] * n
        for f in ks:
            J = np.asarray(o['poses'][str(f)], float); T = np.asarray(fr[f]['c2w'], float); c = T[:3, 3]; pel[f] = J[0]; bx = boxes.get(f, {}).get(pid)
            if T[2, 2] < -.4 and np.linalg.norm(J[0, :2] - c[:2]) < .3: fo[f] = True   # d41 r2: was any joint < .35 m (deleted a real person standing next to the wearer, Loc16 172.6)
            elif T[2, 2] < -.4 and bx is not None and sam.get(f) and MK is not None:
                m = max(sam[f], key=lambda d: D.iou(d['box'], bx))
                cb = [max(bx[0], 0), max(bx[1], 0), min(bx[2], IW), min(bx[3], IH)]; mb = m['box']
                edge = mb[3] >= IH - 10 or mb[2] >= IW - 5 or mb[0] <= 5
                if (D.iou(mb, cb) >= .2 or ioa(mb, cb) >= .6) and edge and mb[1] >= IH * 200 / 480:
                    B, _ = D.body_pts(J, True); u, v, ok = proj(B, fr[f]); ch = np.isin(LBL, list(CHEST))
                    mk = MK(m['row']); cov = mk[v[ok & ch].astype(int), u[ok & ch].astype(int)].mean() if (ok & ch).sum() >= 5 else 0.
                    if cov < .3: fo[f] = True
            si = sit_info(J, fz, Fo)
            if si: sitf[f] = True; st[f] = si
            if sam.get(f) and MK is not None:
                r = occ_frame(J, fr[f], sam[f], MK, Fw)
                if r: jd[f] = True; ff[f] = r['front']; fb[f] = r['behind']; occl[f] = r['occl']
        for kind, fl in (('front', ff), ('behind', fb)):
            for a, b in runs_win(fl, jd):
                oc = [x for f in range(a, b + 1) if fl[f] for x in occl.get(f, [])]
                res['occ'].append(dict(pid=pid, kind=kind, f=[a, b], t=[round(t0 + a / 15, 2), round(t0 + b / 15, 2)], flagged=int(fl[a:b + 1].sum()),
                                       judged=int(jd[a:b + 1].sum()), occluder=max(set(oc), key=oc.count) if oc else None))
        for a, b in D.runs(sitf, 15):
            Pp = pel[a:b + 1]; med = np.nanmedian(Pp, 0); rng = float(np.nanmax(np.linalg.norm(Pp[:, :2] - med[:2], axis=1))); zs = float(np.nanstd(Pp[:, 2]))
            ids = [x[0] for x in st[a:b + 1] if x]; tops = [x[1] for x in st[a:b + 1] if x and x[1] is not None]
            res['sit'].append(dict(pid=pid, f=[a, b], t=[round(t0 + a / 15, 2), round(t0 + b / 15, 2)], range_m=round(rng, 3), zstd_m=round(zs, 3),
                                   seat=max(set(ids), key=ids.count), seat_top=round(float(np.median(tops)), 3) if len(tops) >= .5 * len(ids) else None,
                                   drift=bool(rng > .15 or zs > .04)))
        for a, b in D.runs(fo, 5): res['own'].append(dict(pid=pid, f=[a, b], t=[round(t0 + a / 15, 2), round(t0 + b / 15, 2)], track_frames=len(ks)))
    ids = [o['id'] for o in P]
    for i, p in enumerate(ids):
        for q in ids[i + 1:]:
            fl = np.zeros(n, bool)
            for f, bb in boxes.items():
                if p in bb and q in bb and D.iou(bb[p], bb[q]) >= .5:
                    ms = [d for d in sam.get(f, []) if D.iou(d['box'], bb[p]) >= .3 or D.iou(d['box'], bb[q]) >= .3]
                    if len(ms) <= 1: fl[f] = True
            for a, b in D.runs(fl, 8):
                sup = {}
                for x in (p, q):  # SAM support: mean best IoU over the overlap
                    sup[x] = float(np.mean([max([D.iou(d['box'], boxes[f][x]) for d in sam.get(f, [])] or [0]) for f in range(a, b + 1) if f in boxes and x in boxes[f]]))
                res['dup'].append(dict(pids=[p, q], f=[a, b], t=[round(t0 + a / 15, 2), round(t0 + b / 15, 2)], sam_iou={k: round(v, 2) for k, v in sup.items()}))
    return res
def main(scp, samdir, outp):
    s = json.load(open(scp)); sam, M = load_sam(samdir); r = analyze(s, sam, M); r['scene'] = scp
    json.dump(r, open(outp, 'w'))
    print(outp, r['persons'], 'few', r['few'], 'occ', [(e['pid'], e['kind'], e['t'], e['occluder']) for e in r['occ']],
          'sitdrift', [(e['pid'], e['t'], e['range_m'], e['zstd_m']) for e in r['sit'] if e['drift']], 'own', [(e['pid'], e['t']) for e in r['own']],
          'dup', [(e['pids'], e['t'], e['sam_iou']) for e in r['dup']])
if __name__ == '__main__': main(*sys.argv[1:4])
