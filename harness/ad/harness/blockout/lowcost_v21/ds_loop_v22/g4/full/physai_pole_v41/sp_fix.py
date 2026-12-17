#!/usr/bin/env python3
"""sp_fix.py SCENE_IN SCENE_OUT KEY [--log LOG.json] [--detect-only] (physai_pole_v41: add missing traffic signs / signal heads, rules only, no large model)
Detection = sp_detect.py (photo segmentation 7/6 components x real LiDAR depth in the same frame, clustered across >= 3 frames; ignored if sign/pole parts exist within 1 m, inside a building/wall/tree box, too large (billboard), too high/low, or on a lane).
Fix:
  sign (cls 7): thin board 0.06 m thick, width/height = observed median (clamped to [0.4,2.5]x[0.4,2.0]), facing the mean direction of the observing cameras, colour = median colour of the photo blob;
             a thin pole within 1 m -> only the sign is attached (pole exists); otherwise a d0.08 post is added (ground -> sign bottom). Several signs within 0.6 m share one post.
  signal light (cls 6): head box 0.35x0.35xmax(h,0.8), facing the observing cameras; with a thin pole only the head is attached, otherwise a d0.15 post is added.
  Only one of any new objects within 0.8 m is kept.
v3: detection uses sp_detect v3 with the extra flush rule (more than half the ring LiDAR points at the sign's depth = attached to a facade / vehicle body / advertising column / box; not added); log gains skip_flush.
Gold segments and night segments (night_tier.json or median brightness of the upper photo half < 70) are output unchanged (identical bytes); segments without changes are byte-identical; writes .new then mv."""
import json, os, sys, shutil, numpy as np, cv2, glob
C = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, C)
import sp_detect
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
GOLD = set(t.split('/')[-2] if '/' in t else t for x in (open(G4 + '/physai_wall_v40/list_gold.txt') if os.path.exists(G4 + '/physai_wall_v40/list_gold.txt') else ()) for t in x.split())
NIGHT = set((json.load(open(G4 + '/chain_physai_v40/night_tier.json'))['keys'] if os.path.exists(G4 + '/chain_physai_v40/night_tier.json') else []))
def is_day(key):
    br = []
    for fp in sorted(glob.glob(f'{sp_detect.ST}/{key}/materials/frames_all/*.jpg'))[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    return bool(br) and float(np.median(br)) >= 70
def Rface(n):
    n = np.array([n[0], n[1], 0.]); n /= np.linalg.norm(n); y = np.cross([0, 0, 1.], n)
    return np.stack([n, y, [0, 0, 1.]], 1)       # local x = sign face normal
def part(shape, c, s, R, role, rgb, **k):
    d = dict(shape=shape, center=[float(v) for v in c], size=[float(v) for v in s], R=np.asarray(R).tolist(), role=role, rgb=[float(v) for v in rgb]); d.update(k); return d
def sbox(parts):
    P = []
    for p in parts:
        c = np.asarray(p['center']); e = np.abs(np.asarray(p['R'], float)) @ (np.asarray(p['size']) / 2); P += [c - e, c + e]
    P = np.array(P); lo, hi = P.min(0), P.max(0)
    return [dict(frame=-1, center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())]
def main(sin, sout, key, logp=None, detect_only=False):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key, add=0, plate_only=0)
    def same():
        if not detect_only: shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout)
        wl()
    def wl():
        if logp: json.dump(log, open(logp + '.new', 'w'), ensure_ascii=False, indent=1); os.replace(logp + '.new', logp)
    if key in GOLD and not detect_only and not os.environ.get('SP_GOLD_TEST'): log['skip'] = 'gold'; same(); print(key, 'skip gold'); return
    if key in NIGHT: log['skip'] = 'night_tier'; same(); print(key, 'skip night'); return
    if not is_day(key): log['skip'] = 'night_dark'; same(); print(key, 'skip night (dark)'); return
    wd = os.path.join(os.path.dirname(os.path.abspath(sout)), '_sp'); os.makedirs(wd, exist_ok=True)
    det = wd + f'/{key}.det.json'
    sp_detect.main(sin, key, det)
    R = json.load(open(det)); S = json.load(open(sin))
    log['skip_flush'] = sum(1 for c in R['clusters'] if c['why'] == ['flush'])   # v3: blocked only because "attached to a surface" (would otherwise be added)
    ids = {o.get('id') for o in S['objects']}
    new = []; posts = []; placed = []
    for n, c in enumerate(sorted([c for c in R['clusters'] if c['missing']], key=lambda c: -c['nf'])):
        X = np.array(c['c']); g0 = c['ground']
        if any(np.linalg.norm(X - p) < 0.8 for p in placed): continue
        cams = np.array(c['cams']); v = cams[:, :2].mean(0) - X[:2]
        if np.linalg.norm(v) < 0.5: continue
        Rf = Rface(v); parts = []; pole = bool(c['pole'])
        rgb = np.asarray(c['rgb'], float); rgb = (rgb * (0.6 / rgb.max()) if 0 < rgb.max() < 0.6 else rgb).round(3).tolist()   # v2: backlit signs are dark in photos; brightened so the brightest channel >= 0.6
        # v2: without an existing pole, elevated ones (bottom > 4 m above ground, mostly hanging signal lights or gantry signs) or those < 3 m from the trajectory are not added -- support unknown, a post would stand in the lane
        if not pole and (c['zb'] - g0 > 4.0 or c['dtraj'] < 3.0): log.setdefault('skip_high', 0); log['skip_high'] += 1; continue
        if c['cls'] == 7:
            w = float(np.clip(c['w'], 0.4, 1.5)); h = float(np.clip(c['h'], 0.4, 1.5))   # v2: upper limit 1.5 (v1 2.5/2.0 too large)
            zc = max(X[2], g0 + 0.3 + h / 2)
            parts.append(part('box', [X[0], X[1], zc], [0.06, w, h], Rf, 'face', rgb))
            top_post = zc - h / 2; dia = 0.08; cat = 'sign'
        else:
            h = float(max(c['h'], 0.8)); zc = max(X[2], g0 + 1.5 + h / 2)
            parts.append(part('box', [X[0], X[1], zc], [0.35, 0.35, h], Rf, 'head', [0.15, 0.15, 0.15]))
            top_post = zc - h / 2; dia = 0.15; cat = 'traffic light'
        if not pole and not any(np.linalg.norm(X[:2] - p) < 0.6 for p in posts):
            L = top_post - g0
            if L > 0.2:
                pc = X[:2] - Rf[:2, 0] * (0.03 + dia / 2)     # the post is behind the sign
                parts.append(part('cyl', [pc[0], pc[1], g0 + L / 2], [dia, dia, L], np.eye(3), 'pole', [0.45, 0.45, 0.47], axis=2))
                posts.append(X[:2])
        oid = f'sp_v41_{n:02d}'
        while oid in ids: oid += 'b'
        ids.add(oid)
        o = dict(id=oid, category=cat, kind='static', parts=parts, boxes=sbox(parts),
                 provenance=f'physai_pole_v41: photo seg cls {c["cls"]} x sensor depth, {c["nf"]} frames ({c["frames"][0]}-{c["frames"][-1]}); size/colour from photo; ' + ('plate on existing pole ' + c['pole'][0] if pole else 'post = template to LiDAR ground'))
        new.append(o); placed.append(X)
        if pole: log['plate_only'] += 1
        else: log['add'] += 1
    log['new'] = [dict(id=o['id'], cat=o['category'], c=[round(v, 2) for v in o['parts'][0]['center']]) for o in new]
    if detect_only or not new: same() if not detect_only else wl(); print(key, 'new', len(new)); return
    S['objects'].extend(new)
    json.dump(S, open(sout + '.new', 'w')); os.replace(sout + '.new', sout); wl()
    print(key, 'add', log['add'], 'plate_only', log['plate_only'])
if __name__ == '__main__':
    a = sys.argv[1:]; lg = None; do = '--detect-only' in a
    a = [x for x in a if x != '--detect-only']
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(a[0], a[1], a[2], lg, do)
