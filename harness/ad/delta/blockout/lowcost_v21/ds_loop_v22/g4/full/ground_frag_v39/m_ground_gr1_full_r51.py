#!/usr/bin/env python3
"""m_ground_gr1_full_r51.py (r5.1 step 1, new file): same as m_ground_gr1_full.py, but Waymo GR2 road polygons are cleaned into a copy before being fed to GR1:
  - remove driveway (small driveway strips in the map attached to side roads that form a "comb" and become dark teeth after merging into carpark) -> terrain;
  - small drivable_area pieces not connected to the main road, area < MIN_A m^2 and farther than NEAR_D m from the camera trajectory (side-road stubs cut at the ROI edge) are removed -> terrain;
  - walkway_lidar_lowconf (LiDAR sidewalk band): closing 2 m then opening 1 m (fill comb gaps, remove thin teeth), fragments < 20 m^2 removed.
The copy is written to v7_ground_v39/gr2_r51/<key>.json, the original gr2/ is untouched. nuScenes official maps unchanged.
  m_ground_gr1_full_r51.py --in scene.json --key KEY --out OUTDIR
"""
import sys, os, json
import numpy as np
from shapely.geometry import shape, mapping, MultiPoint
from shapely.ops import unary_union
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/outdoor_gold_v27/arch/GR1'))
import m_ground_rebuild_w as G
F = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
OUT2 = F + '/v7_ground_v39/gr2_r51'
MIN_A = 400.0; NEAR_D = 15.0


def parts(g):
    return list(g.geoms) if hasattr(g, 'geoms') else ([g] if not g.is_empty else [])


def prep(key, scene_path):
    src = f'{F}/gr2/{key}.json'
    if not os.path.exists(src): return None
    g = json.load(open(src)); r = g.get('regions', {}); aux = g.get('regions_aux', {}); log = {}
    s = json.load(open(scene_path)); cam = np.array([[f['c2w'][0][3], f['c2w'][1][3]] for f in s['frames']])
    path = MultiPoint(cam).convex_hull
    if r.get('driveway'):
        log['driveway_removed_m2'] = round(shape(r['driveway']).buffer(0).area); r['driveway'] = None
    if r.get('drivable_area'):
        d = shape(r['drivable_area']).buffer(0); ps = parts(d)
        main_ = max(ps, key=lambda p: p.area) if ps else None
        keep = [p for p in ps if p is main_ or p.area >= MIN_A or p.distance(path) <= NEAR_D]
        log['drivable_small_removed'] = len(ps) - len(keep); log['drivable_small_removed_m2'] = round(sum(p.area for p in ps if p not in keep))
        r['drivable_area'] = mapping(unary_union(keep)) if keep else None
    if aux.get('walkway_lidar_lowconf'):
        w = shape(aux['walkway_lidar_lowconf']).buffer(0).buffer(2.0).buffer(-2.0).buffer(-1.0).buffer(1.0)
        w = unary_union([p for p in parts(w) if p.area >= 20])
        log['walkway_m2'] = [round(shape(aux['walkway_lidar_lowconf']).area), round(w.area)]
        aux['walkway_lidar_lowconf'] = mapping(w) if not w.is_empty else None
    g['regions'] = r; g['regions_aux'] = aux; g['r51_prep'] = log
    os.makedirs(OUT2, exist_ok=True); json.dump(g, open(f'{OUT2}/{key}.json', 'w'))
    return log


if __name__ == '__main__':
    a = sys.argv; key = a[a.index('--key') + 1]; inp = a[a.index('--in') + 1]
    G.MAPD = F + '/map/gt_footprints_nullfixed'
    G.STG = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
    G.GR2 = OUT2
    if key.startswith('waymo_'):
        print('r51_prep', json.dumps(prep(key, inp)), flush=True)
    G.main()
