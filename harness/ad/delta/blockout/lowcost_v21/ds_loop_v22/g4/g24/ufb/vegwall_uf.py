#!/usr/bin/env python
"""vegwall_uf.py (UF-B) -- class VEGWALL: 'wall' entities (RANSAC wall line / poly stuff walls, or part walls) whose LiDAR
volume is mostly vegetation (tree rows / hedges read as 'static building points').
  detect: vegwall_uf.py detect LABEL KEY SCENE        -> JSON line (count, ids)
  fix   : vegwall_uf.py fix KEY IN OUT_DIR            -> removes flagged walls (OUT_DIR/scene.json + log.json)
Flag: category wall, height >= 2.5 m, >= 50 sensor LiDAR returns in the wall volume (poly buffered 0.6 m, base+0.3 .. top+0.5),
  vegetation share >= VW_VEG (0.6) and building+wall+fence share <= VW_STRUCT (0.25). Sensor LiDAR only (points_static_sem.npz)."""
import json, sys, os, numpy as np, collections
from shapely.geometry import Polygon, Point, MultiPoint
from scipy.spatial import cKDTree
STG = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
VEG = float(os.environ.get('VW_VEG', 0.6)); STRUCT = float(os.environ.get('VW_STRUCT', 0.25))


def geom(o):
    if 'poly' in o:
        P = np.asarray(o['poly'], float); base = P[:, 2].min(); return Polygon(P[:, :2]), base, base + float(o.get('height') or 3)
    ps = [p for p in o.get('parts') or o.get('boxes') or [] if 'center' in p and 'size' in p]
    if not ps: return None
    C = []
    for p in ps:
        c = np.asarray(p['center'], float); s = np.abs(np.asarray(p['size'], float)); R = np.asarray(p.get('R', np.eye(3)), float)
        C.append(np.array([[a, b, z] for a in (-.5, .5) for b in (-.5, .5) for z in (-.5, .5)]) * s @ R.T + c)
    C = np.vstack(C); return MultiPoint(C[:, :2]).convex_hull, C[:, 2].min(), C[:, 2].max()


def scan(S, key):
    d = np.load(f'{STG}/{key}/materials/points_static_sem.npz'); cls = [str(x) for x in d['seg_classes']]; X = d['xyz']; sem = d['sem']
    kd = cKDTree(X[:, :2]); out = []
    for o in S['objects']:
        if o.get('category') != 'wall': continue
        g = geom(o)
        if g is None: continue
        pg, base, top = g
        if top - base < 2.5: continue
        pb = pg.buffer(0.6); c = np.asarray(pb.centroid.coords[0]); r = max(np.linalg.norm(np.asarray(pb.exterior.coords) - c, axis=1))
        idx = np.asarray(kd.query_ball_point(c, r), int)
        if not len(idx): continue
        idx = idx[(X[idx, 2] > base + 0.3) & (X[idx, 2] < top + 0.5)]
        import shapely; m = shapely.contains_xy(pb, X[idx, 0], X[idx, 1]); idx = idx[m]
        n = len(idx)
        if n < 50: continue
        h = collections.Counter(cls[sem[i]] for i in idx)
        veg = h.get('vegetation', 0) / n; st = sum(h.get(k, 0) for k in ('building', 'wall', 'fence')) / n
        if veg >= VEG and st <= STRUCT:
            out.append(dict(id=o['id'], n=n, veg=round(veg, 2), struct=round(st, 2), H=round(top - base, 1)))
    return out


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'detect':
        S = json.load(open(a[3])); r = scan(S, a[2]); print(json.dumps(dict(label=a[1], key=a[2], VEGWALL=len(r), ids=[x['id'] for x in r])))
    else:
        key, inp, out = a[1:4]; S = json.load(open(inp)); r = scan(S, key); ids = {x['id'] for x in r}
        S['objects'] = [o for o in S['objects'] if o.get('id') not in ids]; os.makedirs(out, exist_ok=True)
        json.dump(S, open(out + '/scene.json', 'w')); json.dump(dict(key=key, inp=inp, removed=r), open(out + '/log.json', 'w'), indent=1)
        print(json.dumps(dict(key=key, removed=len(r))))
