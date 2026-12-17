import os
# carve35.py FINAL_IN FINAL_OUT KEY LOG.json : W351 "camera centre inside a solid" generic fix on a DS static scene (final_class.json).
# Camera path = every frame of every e18w window of KEY (free space: the wearer's head was there).
# per object hit (R1 set: not floor/ceiling/rug/door/window/picture/tv/lamp/plant-leaf..., see NOSOLID):
#  wall-like (category wall/railing/partition, thin axis < .3 m): cut a doorway through it: along the long horizontal axis
#     [min-0.45, max+0.45] of the camera crossing (>= .9 m wide), from the bottom up to max camera height + .45 m (lintel kept).
#  other: (1) shrink one face per intruding part so all camera points clear by .2 m, if each part keeps >= 50 % of its size on that axis
#         (2) else shift the whole object along a horizontal axis of the intruding part, smallest shift <= .8 m that clears all parts by .2 m
#             and does not push it into a wall by more than .05 m
#         (3) else drop the object if the camera is inside it >= 15 frames (1 s), otherwise leave it (skip_few).
# recheck: no camera point inside any solid of the touched objects after the fix.
import json, sys, glob, copy, numpy as np
fi, fo, key, lg = sys.argv[1:5]
NOSOLID = {'floor','ceiling','rug','ground','window','curtain','picture','door','mirror','clock','display','tv','screen','potted_plant','planter','stairs','staircase','step','refrigerator','appliance','oven',
           'human_forearm','human_hand','phone','person','tree','shrub','plant','lamp','foundation','building'}
WALL = {'wall','railing','partition','half_wall','column'}
M = 0.2
def cams():
    C = []
    for w in glob.glob(f'{os.environ["V2B_HV"]}/e18w/{key}_*_*/scene.json'):
        s = json.load(open(w)); C += [np.array(f['c2w'])[:3, 3] for f in s['frames']]
    return np.array(C)
C = cams()
def parts(o): return [p for p in (o.get('parts') or []) if 'center' in p and 'size' in p]
def loc(p, X):
    R = np.array(p.get('R', np.eye(3))); return (X - np.array(p['center'])) @ R
def inside(p, X, m=0.02):
    return np.all(np.abs(loc(p, X)) < np.array(p['size']) / 2 - m, 1)
def near(p, X, m=M):
    return np.all(np.abs(loc(p, X)) < np.array(p['size']) / 2 + m, 1)
def upaxis(p):
    R = np.array(p.get('R', np.eye(3))); return int(np.argmax(np.abs(R[2, :])))
def setbox(p, lo, hi):
    R = np.array(p.get('R', np.eye(3))); c = np.array(p['center']); q = dict(p)
    q['center'] = (c + R @ ((lo + hi) / 2)).round(4).tolist(); q['size'] = (hi - lo).round(4).tolist(); return q
s = json.load(open(fi)); log = []
walls = [p for o in s['objects'] if str(o.get('category')) in WALL for p in parts(o)]
for o in s['objects']:
    cat = str(o.get('category')).split('__#')[0]
    if cat in NOSOLID or o.get('kind') in ('human', 'dynamic'): continue
    ps = parts(o)
    if not ps or not any(inside(p, C).any() for p in ps): continue
    before = copy.deepcopy(o); act = None
    hitp = [i for i, p in enumerate(ps) if inside(p, C).any()]
    if cat in WALL and all(min(ps[i]['size']) < .3 for i in hitp):
        newp = [p for i, p in enumerate(ps) if i not in hitp]
        for i in hitp:
            p = ps[i]; sz = np.array(p['size']) / 2; up = upaxis(p); ax = [a for a in range(3) if a != up]
            a1 = max(ax, key=lambda a: sz[a]); d = loc(p, C[inside(p, C, 0.0)])
            lo1, hi1 = d[:, a1].min() - .45, d[:, a1].max() + .45
            if hi1 - lo1 < .9: m_ = (lo1 + hi1) / 2; lo1, hi1 = m_ - .45, m_ + .45
            top = min(sz[up], d[:, up].max() + .45)
            lo, hi = -sz.copy(), sz.copy()
            for a_lo, a_hi in ((-sz[a1], lo1), (hi1, sz[a1])):
                if a_hi - a_lo > .08:
                    l2, h2 = lo.copy(), hi.copy(); l2[a1], h2[a1] = a_lo, a_hi; newp.append(setbox(p, l2, h2))
            if sz[up] - top > .05:
                l2, h2 = lo.copy(), hi.copy(); l2[a1], h2[a1] = max(lo1, -sz[a1]), min(hi1, sz[a1]); l2[up] = top; newp.append(setbox(p, l2, h2))
        o['parts'] = newp; act = 'doorway'
    else:
        plan = {}
        for i in hitp:
            p = ps[i]; sz = np.array(p['size']) / 2; d = loc(p, C[inside(p, C, 0.0)]); best = None
            upa = upaxis(p)
            for a in range(3):
                for sg in (1, -1):
                    if a == upa and sg > 0: continue   # never lower the top under the head: the body column below the camera is free space too
                    lo, hi = -sz.copy(), sz.copy()
                    if sg > 0: hi[a] = d[:, a].min() - M
                    else: lo[a] = d[:, a].max() + M
                    keep = (hi[a] - lo[a]) / (2 * sz[a])
                    if keep >= .5 and (best is None or keep > best[0]): best = (keep, lo, hi)
            plan[i] = best
        if all(plan[i] is not None for i in hitp):
            for i in hitp: ps[i].update(setbox(ps[i], plan[i][1], plan[i][2]))
            o['parts'] = ps; act = 'shrink'
        else:
            p0 = ps[hitp[0]]; R = np.array(p0.get('R', np.eye(3))); up = upaxis(p0); best = None
            for a in [a for a in range(3) if a != up]:
                for sg in (1, -1):
                    for sh in np.arange(.05, .81, .05):
                        v = R[:, a] * sg * sh; v[2] = 0
                        moved = [dict(p, center=(np.array(p['center']) + v).tolist()) for p in ps]
                        if any(near(q, C, M - .02).any() for q in moved): continue
                        wall_pen = 0
                        for q in moved:
                            for w in walls:
                                d = loc(w, np.array([q['center']])); wall_pen = max(wall_pen, float(np.min(np.array(w['size']) / 2 + np.abs(np.array(q['size'])).max() / 2 - np.abs(d))) if np.all(np.abs(d) < np.array(w['size']) / 2) else 0)
                        if wall_pen > .05: continue
                        if best is None or sh < best[0]: best = (sh, moved)
                        break
            if best: o['parts'] = best[1]; act = 'shift %.2f' % best[0]
            elif sum(inside(p, C).sum() for p in ps) >= 15: o['_drop'] = True; act = 'drop'
            else: act = 'skip_few'
    after_in = 0 if o.get('_drop') else int(sum(inside(p, C).sum() for p in parts(o)))
    log.append(dict(key=key, id=o['id'], cat=cat, act=act, n_in_before=int(sum(inside(p, C).sum() for p in parts(before))), n_in_after=after_in, parts_before=len(parts(before)), parts_after=0 if o.get('_drop') else len(parts(o))))
s['objects'] = [o for o in s['objects'] if not o.get('_drop')]
for o in s['objects']:
    if o.get('parts') is not None and o.get('boxes') is not None and log and any(l['id'] == o['id'] for l in log): o['boxes'] = [dict(p, frame=-1) for p in o['parts']]
json.dump(s, open(fo, 'w')); json.dump(log, open(lg, 'w'), indent=0)
for l in log: print(l)
