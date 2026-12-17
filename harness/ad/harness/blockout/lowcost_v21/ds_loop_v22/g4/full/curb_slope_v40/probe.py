import sys, json, numpy as np
from shapely.geometry import Polygon, Point
s = json.load(open(sys.argv[1])); fi = int(sys.argv[2]); fw = float(sys.argv[3]); lt = float(sys.argv[4])
M = np.array(s['frames'][fi]['c2w']); c = M[:3, 3]; f = M[:3, 2]; h = f[:2] / np.linalg.norm(f[:2]); l = np.array([-h[1], h[0]])
p = c[:2] + h * fw + l * lt; print('cam', c.round(2), 'probe', p.round(2))
for o in s['objects']:
    if not o.get('poly'): continue
    P = np.asarray(o['poly'], float)
    if len(P) < 3: continue
    try:
        g = Polygon(P[:, :2]).buffer(0)
    except Exception: continue
    if g.distance(Point(p)) < 0.6:
        print(o.get('id'), o.get('category'), o.get('kind'), 'h', o.get('height'), 'th', o.get('thickness'), 'z', P[:, 2].min().round(2), P[:, 2].max().round(2), 'area', round(g.area, 1), 'col', o.get('color'), (o.get('provenance') or {}).get('module'), str((o.get('provenance') or {}).get('note', ''))[:60])
