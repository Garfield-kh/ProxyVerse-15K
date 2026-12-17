#!/usr/bin/env python3
# fl_detect.py (fix_day_v42 class 6 detection: unsupported floating objects). fl_fix.py imports it.
#  ground: poly vertices of terrain/road/sidewalk/curb/crosswalk/ground; take median z of 8 vertices nearest object footprint center (do not judge if farthest >15 m). Floating threshold FL_GAP=1.5 m.
#  object bottom = lowest z of all part bounding boxes. Slope guardrail: bottom must also be 0.5 m above highest of nearest 30 ground points (otherwise it grows on slope and ground mesh is low). Floating = bottom - ground > FL_GAP(1.0 m), and bounding box (padded 0.3 m around, extended down to ground) does not intersect any other solid (non-ground class).
#  not checked: ground classes, canopy (roof), building/wall (building has its own bottom), sky classes, dynamic objects, signal arm/wire/bridge/overpass/sign gantry.
import json, sys, os, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fixlib import pbox
FLAT = ('terrain','road','sidewalk','curb','crosswalk','ground','marking','lane','parking','grass','water')
SKIP = FLAT + ('canopy','building','wall','sky','signal arm','wire','bridge','overpass','gantry','sign gantry','tunnel','ceiling','roof')
GAP = float(os.environ.get('FL_GAP', 1.5))
VEG = ('tree','bare tree','palm tree','shrub','bush','hedge','vegetation','conifer')   # vegetation does not count as support (a tree cannot support a tree)
def ob_box(o):
    B = []
    for p in o.get('parts') or []:
        if p.get('center') is None or p.get('size') is None: continue
        try: B.append(pbox(p))
        except Exception: pass
    if not B: return None
    return np.min([b[0] for b in B], 0), np.max([b[1] for b in B], 0)
def detect(S):
    G = []
    for o in S['objects']:
        if str(o.get('category')).lower() in FLAT and o.get('poly'):
            G += [q[:3] for q in o['poly'] if len(q) >= 3]
    if not G: return [], {}
    G = np.asarray(G, float); T = cKDTree(G[:, :2])
    sol = []
    for i, o in enumerate(S['objects']):
        c = str(o.get('category')).lower()
        if c in FLAT: continue
        b = ob_box(o)
        if b is None and o.get('poly'):
            P = np.asarray(o['poly'], float); z1 = P[:, 2].max(); th = o.get('thickness') or 0; h = o.get('height') or 0
            z0 = P[:, 2].min() if h else z1 - th; b = (np.r_[P[:, :2].min(0), z0], np.r_[P[:, :2].max(0), max(z1, z0 + h)])
        if b is None: continue
        sol.append((i, c, b[0], b[1]))
    lo = np.array([s[2] for s in sol]); hi = np.array([s[3] for s in sol]); hits = []; info = {}
    for n, (i, c, a, b) in enumerate(sol):
        o = S['objects'][i]
        if c in SKIP or o.get('kind') == 'dynamic': continue
        xy = (a[:2] + b[:2]) / 2; dd, idx = T.query(xy, k=8)
        if not np.isfinite(dd).all() or dd.max() > 15: continue
        g = float(np.median(G[idx, 2])); gap = a[2] - g
        if gap <= GAP: continue
        d30, i30 = T.query(xy, k=30); gmax = float(G[i30[np.isfinite(d30)], 2].max())
        if a[2] - gmax <= 0.5: continue   # slope guard: bottom within elevation range of nearest 30 ground points = grows on slope, ground mesh lags, not floating
        qa = np.r_[a[:2] - 0.3, g - 0.1]; qb = np.r_[b[:2] + 0.3, b[2] + 0.3]
        ov = np.all(lo <= qb, 1) & np.all(hi >= qa, 1); ov[n] = False
        sup = [S['objects'][sol[m][0]].get('id') for m in np.where(ov)[0] if sol[m][1] not in FLAT and sol[m][1] not in VEG]
        if sup: continue
        hits.append(i); info[o.get('id')] = dict(cat=c, gap=round(gap, 2), bottom=round(float(a[2]), 2), ground=round(g, 2), size=[round(float(x), 1) for x in (b - a)])
    # second pass: part level (buildings checked too). In multi-part objects (trees, buildings, etc.), part groups not connected to the lowest part (bounding boxes padded 0.15 m do not intersect), if bottom - ground > GAP and they touch no other object -> floating part.
    pinfo = {}
    for n, (i, c, a, b) in enumerate(sol):
        o = S['objects'][i]
        if (c in SKIP and c != 'building') or o.get('kind') == 'dynamic': continue
        P = [(j, pbox(p)) for j, p in enumerate(o.get('parts') or []) if p.get('center') is not None and p.get('size') is not None]
        if len(P) < 2: continue
        m = len(P); adj = [[] for _ in range(m)]
        for u in range(m):
            for v in range(u + 1, m):
                if np.all(P[u][1][0] - 0.15 <= P[v][1][1]) and np.all(P[v][1][0] - 0.15 <= P[u][1][1]): adj[u].append(v); adj[v].append(u)
        root = int(np.argmin([q[1][0][2] for q in P])); seen = {root}; st = [root]
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in seen: seen.add(v); st.append(v)
        rest = [u for u in range(m) if u not in seen]
        if not rest: continue
        ra = np.min([P[u][1][0] for u in rest], 0); rb = np.max([P[u][1][1] for u in rest], 0)
        dd, idx = T.query((ra[:2] + rb[:2]) / 2, k=8)
        if not np.isfinite(dd).all() or dd.max() > 15: continue
        g = float(np.median(G[idx, 2]))
        if ra[2] - g <= GAP: continue
        qa = np.r_[ra[:2] - 0.15, ra[2] - 0.3]; qb = rb + 0.15
        ov = np.all(lo <= qb, 1) & np.all(hi >= qa, 1); ov[n] = False
        if any(sol[q][1] not in FLAT and sol[q][1] not in VEG for q in np.where(ov)[0]): continue
        pinfo[o.get('id')] = dict(cat=c, parts=[P[u][0] for u in rest], n_parts=m, gap=round(float(ra[2] - g), 2), size=[round(float(x), 1) for x in (rb - ra)])
    info['_parts'] = pinfo
    return hits, info
if __name__ == '__main__':
    S = json.load(open(sys.argv[1])); h, inf = detect(S); print(json.dumps(dict(n=len(h), objs=inf), ensure_ascii=False))
