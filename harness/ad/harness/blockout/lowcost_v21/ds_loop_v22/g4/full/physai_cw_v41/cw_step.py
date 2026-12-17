#!/usr/bin/env python3
"""cw_step.py SCENE_IN SCENE_OUT KEY [--log LOG.json] [--detect-only] (physai_cw_v41: missing crosswalks in PhysicalAI-AV -> recognised from the photo top view)
1. bev.py: project photos onto the road surface as a 0.1 m top view (only pixels with photo segmentation = road, within 4-14 m).
2. bar detection (rules only, no large model): cells brighter than the 3 m neighbourhood median by >= TH = paint; connected components by minimum rotated rectangle, length 1.2-8 m, width 0.15-1.0 m, length >= 2.5x width, fill >= 0.5 (v2) = bar candidates.
3. grouping: two bars with direction difference < 12 deg, offset along the bar < 1.5 m, perpendicular spacing 0.5-2.5 m are linked (v2); >= 5 connected regular bars (median bar length >= 2 m, consistent lengths, median neighbour spacing 0.6-1.6 m, v3) = one crosswalk (lane dashes are >= 6 m apart along the bar and >= 3 m between lanes, so they do not link).
3b. v4: gaps between neighbouring bars >= 1.6x the median spacing are filled with bars at the median spacing (<= 3 per gap).
4. each bar adds a crosswalk object from its bounding rectangle (white, thickness 0.01, on the road +13 mm; road height from the scene road surface, else LiDAR ground).
Not added within 1 m of an existing crosswalk object. Gold segments and night/rain tier segments are output unchanged. Writes .new then mv; rejects output == input."""
import json, os, sys, numpy as np, cv2, math
def thmed(ths):
    # undirected bar angles: median modulo pi (double-angle reference direction, then unwrapped to within +-pi/2 of the reference)
    t = np.asarray(ths, float); ref = 0.5 * math.atan2(np.sin(2 * t).mean(), np.cos(2 * t).mean())
    return float(ref + np.median((t - ref + math.pi / 2) % math.pi - math.pi / 2))
C = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, C)
import bev
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
GOLD = set(t.split('/')[-2] if '/' in t else t for x in (open(G4 + '/physai_wall_v40/list_gold.txt') if os.path.exists(G4 + '/physai_wall_v40/list_gold.txt') else ()) for t in x.split())
NIGHT = set((json.load(open(G4 + '/chain_physai_v40/night_tier.json'))['keys'] if os.path.exists(G4 + '/chain_physai_v40/night_tier.json') else []))
TH = float(os.environ.get('CW_TH', 20))
def is_day(key):
    # as in cls_probe/oh_probe: daytime only when the median brightness of the upper photo half is >= 70 (night_tier.json misses some night segments, e.g. ndc451eb4)
    import glob
    br = []
    for fp in sorted(glob.glob(f'{bev.ST}/{key}/materials/frames_all/*.jpg'))[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    return bool(br) and float(np.median(br)) >= 70
def axis_ok(comp, bars, CAM):
    # v5: bar direction must be roughly parallel or perpendicular to the nearest driving direction (<= 15 deg in any frame within 25 m); diagonal chevrons (~45 deg) are rejected
    th = thmed([bars[j]['th'] for j in comp]); c = np.mean([bars[j]['c'] for j in comp], 0)
    # driving directions of all frames within 25 m of the crosswalk; any frame suffices (turning at an intersection: the approach direction is perpendicular to the cross street)
    best = 90.0
    for i in np.nonzero(((CAM[:, :2] - c) ** 2).sum(1) < 625)[0]:
        a, b = max(0, i - 3), min(len(CAM) - 1, i + 3); h = CAM[b, :2] - CAM[a, :2]
        if np.linalg.norm(h) < 0.3: continue
        d = abs(math.degrees(th - math.atan2(h[1], h[0]))) % 90; best = min(best, d, 90 - d)
    return best <= 15 if best < 90 else True
def detect(G, CNT, lo, res):
    valid = CNT > 0
    g8 = G.clip(0, 255).astype(np.uint8)
    fill = cv2.inpaint(g8, (~valid).astype(np.uint8), 3, cv2.INPAINT_TELEA) if (~valid).any() else g8
    bg = cv2.medianBlur(fill, 31).astype(np.float32)
    paint = (valid & (G - bg >= TH)).astype(np.uint8)
    paint = cv2.morphologyEx(paint, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cen = cv2.connectedComponentsWithStats(paint, 8)
    bars = []
    for i in range(1, n):
        if stats[i, 4] < 15: continue
        ys, xs = np.nonzero(lab[stats[i, 1]:stats[i, 1] + stats[i, 3], stats[i, 0]:stats[i, 0] + stats[i, 2]] == i)
        pts = np.c_[xs + stats[i, 0], ys + stats[i, 1]].astype(np.float32)
        (cx, cy), (a, b), ang = cv2.minAreaRect(pts)
        L, Wd = max(a, b) * res, min(a, b) * res
        if not (1.2 <= L <= 8 and 0.15 <= Wd <= 1.0 and L >= 2.5 * Wd): continue
        if stats[i, 4] * res * res < 0.5 * L * Wd: continue
        th = math.radians(ang) if a >= b else math.radians(ang + 90)
        box = cv2.boxPoints(((cx, cy), (a, b), ang))
        wx = lo[0] + (box[:, 0] + .5) * res; wy = lo[1] + (box[:, 1] + .5) * res
        bars.append(dict(c=np.array([lo[0] + (cx + .5) * res, lo[1] + (cy + .5) * res]), th=th, L=L, W=Wd, poly=np.c_[wx, wy]))
    # grouping
    nb = len(bars); adj = [[] for _ in range(nb)]
    for i in range(nb):
        for j in range(i + 1, nb):
            a, b = bars[i], bars[j]; dth = abs((a['th'] - b['th'] + math.pi / 2) % math.pi - math.pi / 2)
            if dth > math.radians(12): continue
            u = np.array([math.cos(a['th']), math.sin(a['th'])]); v = np.array([-u[1], u[0]]); d = b['c'] - a['c']
            if abs(d @ u) < 1.5 and 0.5 <= abs(d @ v) <= 2.5: adj[i].append(j); adj[j].append(i)
    def regular(comp):
        # v3: bars long enough (median >= 2.0 m), consistent lengths (quartile ratio <= 1.8), median perpendicular spacing of neighbouring bars 0.6-1.6 m
        Ls = np.array([bars[j]['L'] for j in comp])
        if np.median(Ls) < 2.0 or np.percentile(Ls, 75) > 1.8 * np.percentile(Ls, 25): return False
        th = thmed([bars[j]['th'] for j in comp]); v = np.array([-math.sin(th), math.cos(th)])
        off = np.sort([bars[j]['c'] @ v for j in comp]); gp = np.diff(off); gp = gp[gp > 0.3]
        return len(gp) >= 3 and 0.6 <= np.median(gp) <= 1.6
    seen = set(); groups = []
    for i in range(nb):
        if i in seen: continue
        st = [i]; comp = []
        while st:
            x = st.pop()
            if x in seen: continue
            seen.add(x); comp.append(x); st += adj[x]
        if len(comp) >= 5 and regular(comp): groups.append(comp)
    return bars, groups
def main(sin, sout, key, logp=None, detect_only=False):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    S = json.load(open(sin)); log = dict(key=key)
    def write():
        if not detect_only:
            json.dump(S, open(sout + '.new', 'w')); os.replace(sout + '.new', sout)
        if logp: json.dump(log, open(logp + '.new', 'w'), ensure_ascii=False, indent=1); os.replace(logp + '.new', logp)
    if key in GOLD and not detect_only: log['skip'] = 'gold'; write(); print(key, 'skip gold'); return
    if key in NIGHT: log['skip'] = 'night_tier'; write(); print(key, 'skip night'); return
    if not is_day(key): log['skip'] = 'night_dark'; write(); print(key, 'skip night (dark)'); return
    wd = os.path.join(os.path.dirname(os.path.abspath(sout)), '_cw', key)
    if not (os.environ.get('CW_REUSE') and os.path.exists(wd + '/bev.npz')): bev.main(sin, key, wd)
    Z = np.load(wd + '/bev.npz')
    bars, groups = detect(Z['G'], Z['C'], Z['lo'], float(Z['res']))
    sys.path.insert(0, G4 + '/markings_v39/code'); from mk_common import Surf
    from shapely.geometry import Polygon, Point
    exist = [Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(1.0) for o in S['objects'] if o.get('category') == 'crosswalk' and o.get('poly')]
    surf = Surf(S, ('road',)); camh = float(Z['camh'])
    CAM = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S['frames']])
    new = []; gl = []; IDS = {o.get('id') for o in S['objects']}
    gskip = [gi for gi, comp in enumerate(groups) if not axis_ok(comp, bars, CAM)]
    groups = [comp for gi, comp in enumerate(groups) if gi not in gskip]
    log['skip_diag_groups'] = len(gskip)
    for gi, comp in enumerate(groups):
        added = 0
        # v4: fill missing bars -- in gaps where neighbour spacing >= 1.6x the median spacing, insert bars at the median spacing (at most 3 per gap), length/direction = group median
        th = thmed([bars[j]['th'] for j in comp]); u = np.array([math.cos(th), math.sin(th)]); v = np.array([-u[1], u[0]])
        cs = sorted(comp, key=lambda j: bars[j]['c'] @ v); off = np.array([bars[j]['c'] @ v for j in cs]); gp = np.diff(off)
        mg = float(np.median(gp[gp > 0.3])) if (gp > 0.3).any() else 0
        Lm = float(np.median([bars[j]['L'] for j in comp])); Wm = float(np.median([bars[j]['W'] for j in comp]))
        extra = []
        if mg > 0:
            for a_, b_, g_ in zip(cs[:-1], cs[1:], gp):
                m = int(round(g_ / mg)) - 1
                if g_ >= 1.6 * mg and 1 <= m <= 3:
                    ca, cb = bars[a_]['c'], bars[b_]['c']
                    for t in range(1, m + 1):
                        c = ca + (cb - ca) * t / (m + 1)
                        P = np.array([c + u * Lm / 2 + v * Wm / 2, c - u * Lm / 2 + v * Wm / 2, c - u * Lm / 2 - v * Wm / 2, c + u * Lm / 2 - v * Wm / 2])
                        bars.append(dict(c=c, th=th, L=Lm, W=Wm, poly=P, filled=True)); extra.append(len(bars) - 1)
        for j in comp + extra:
            b = bars[j]
            if any(e.contains(Point(*b['c'])) for e in exist): continue
            z = surf.z(b['poly'], 0.5)
            if np.isnan(z).any():
                ci = int(np.argmin(((CAM[:, :2] - b['c']) ** 2).sum(1))); z = np.where(np.isnan(z), CAM[ci, 2] - camh, z)
            nid = f'pcw_{gi}_{j}'
            while nid in IDS: nid += 'b'   # new id must not collide with existing ids
            IDS.add(nid)
            new.append(dict(id=nid, category='crosswalk', kind='stuff', poly=np.c_[b['poly'], z + 0.013].round(4).tolist(), thickness=0.01,
                            color=[0.96, 0.96, 0.96], map_type='crosswalk', provenance=dict(module='physai_cw_v41', note='photo BEV stripe group (%d bars)' % len(comp))))
            added += 1
        gl.append(dict(g=gi, nbars=len(comp), filled=len(extra), added=added, center=np.mean([bars[j]['c'] for j in comp], 0).round(1).tolist()))
    log.update(nbars=len(bars), groups=gl, added=len(new))
    S['objects'] += new; S.setdefault('fix_log', []).append(dict(module='physai_cw_v41', groups=len(groups), added=len(new)))
    write(); print(key, 'bars', len(bars), 'groups', len(groups), 'added', len(new))
if __name__ == '__main__':
    a = sys.argv[1:]; lg = None; do = '--detect-only' in a; a = [x for x in a if x != '--detect-only']
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(*a[:3], logp=lg, detect_only=do)
