#!/usr/bin/env python3
"""m_ground_island_clean.py (r5.2, new file): delete isolated small pieces in the GR1 output that are not connected to the main road surface (the r4 terrain later fills them with terrain).
Connectivity: connected components of the union of road/sidewalk/curb/parking polygons dilated by 0.05 m; objects in components with area < MIN_A (50 m^2) that are not the largest component are deleted and listed.
Road markings / crosswalks / vehicles / buildings / trees are untouched.
  m_ground_island_clean.py --in scene.json --out OUTDIR
"""
import argparse, json, os
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
CATS = {'road', 'sidewalk', 'curb', 'parking'}
MIN_A = 50.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)
    idx = [i for i, o in enumerate(s['objects']) if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and o.get('category') in CATS]
    geo = [Polygon([p[:2] for p in s['objects'][i]['poly']]).buffer(0) for i in idx]
    U = unary_union([g.buffer(0.05) for g in geo if not g.is_empty])
    comps = list(U.geoms) if hasattr(U, 'geoms') else [U]
    big = max(comps, key=lambda c: c.area)
    small = [c for c in comps if c is not big and c.area - 0.05 * c.length < MIN_A]   # subtract the area of the dilation band
    drop = set()
    if small:
        tree = shapely.STRtree(small)
        for i, g in zip(idx, geo):
            if g.is_empty: continue
            for j in tree.query(g.representative_point(), predicate='within'):
                drop.add(i)
    removed = [[s['objects'][i]['id'], s['objects'][i]['category']] for i in sorted(drop)]
    s['objects'] = [o for i, o in enumerate(s['objects']) if i not in drop]
    s.setdefault('fix_log', {})['m_ground_island_clean_v40'] = dict(components=len(comps), small_components=len(small), removed=len(removed), rule=f'disconnected road/sidewalk/curb islands < {MIN_A} m2')
    json.dump(s, open(f'{a.out}/scene.json', 'w'))
    json.dump(dict(components=len(comps), small=[round(c.area, 1) for c in small], removed=removed), open(f'{a.out}/m_ground_island_clean_log.json', 'w'))
    print(json.dumps(dict(components=len(comps), small_components=len(small), removed=len(removed), small_m2=round(sum(c.area for c in small), 1))))


if __name__ == '__main__':
    main()
