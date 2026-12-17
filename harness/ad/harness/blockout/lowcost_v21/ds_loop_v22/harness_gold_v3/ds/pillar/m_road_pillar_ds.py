

import argparse, json, os, sys
import numpy as np
from shapely.geometry import Polygon, LineString, shape, box as sbox
from shapely import affinity
from shapely.strtree import STRtree
MAPD = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map')
GROUND = {'road', 'terrain', 'sidewalk', 'curb', 'crosswalk', 'lane marking', 'ground', 'parking', 'drivable', 'driveway', 'carpark', 'paint', 'line',
          'stop line', 'road marking', 'other_ground', 'grass', 'vegetation ground'}
POLE = {'pole', 'street lamp', 'streetlight', 'street light', 'lamp', 'traffic sign', 'sign', 'traffic light', 'signal', 'bollard', 'fire hydrant',
        'hydrant', 'sign pole', 'traffic signal', 'utility pole', 'traffic cone', 'cone', 'barrier'}
VEH = ('car', 'truck', 'bus', 'trailer', 'vehicle', 'van', 'bicycle', 'motorcycle', 'bike', 'construction', 'tram', 'train', 'rider', 'pedestrian', 'person')
SOFT = {'tree', 'palm tree', 'palm', 'shrub', 'bush', 'hedge', 'vegetation', 'plant'}
def fp_box(c, s, R):
    R = np.asarray(R if R is not None else np.eye(3), float); h = np.abs(np.asarray(s, float)) / 2
    P = [(np.asarray(c, float) + R @ np.array([sx * h[0], sy * h[1], 0]))[:2] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return Polygon(P).buffer(0)
def solid(o):

    if 'poly' in o:
        h = float(o.get('height') or 0); P = np.asarray(o['poly'], float)
        return (Polygon(P[:, :2]).buffer(0), h) if h > 2 and len(P) >= 3 else None
    ps = [p for p in (o.get('parts') or []) if 'center' in p and 'size' in p] or [b for b in (o.get('boxes') or []) if b.get('frame', -1) == -1 and 'center' in b]
    if not ps:
        return None
    z0 = min(p['center'][2] - abs(p['size'][2]) / 2 for p in ps); z1 = max(p['center'][2] + abs(p['size'][2]) / 2 for p in ps)
    low = [p for p in ps if p['center'][2] - abs(p['size'][2]) / 2 < z0 + 0.5]
    from shapely.ops import unary_union
    return (unary_union([fp_box(p['center'], p['size'], p.get('R')) for p in low]), z1 - z0) if z1 - z0 > 2 else None
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True); ap.add_argument('--out')
    ap.add_argument('--detect-only', action='store_true'); ap.add_argument('--label', default=''); a = ap.parse_args()
    S = json.load(open(a.inp)); objs = S['objects']
    mp = json.load(open(f'{MAPD}/{a.key}.json')); da = mp.get('regions', {}).get('drivable_area'); DA = shape(da).buffer(0) if da else None
    C = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S['frames'] if 'c2w' in f]); EGO = LineString(C[:, :2]).buffer(1.45)
    veh = []
    for o in objs:
        if str(o.get('kind', '')).lower() in ('static', 'stuff', '') or 'poly' in o:
            continue
        if str(o.get('kind', '')).lower() == 'human' or str(o.get('category', '')).lower() in ('pedestrian', 'person', 'human'):
            continue
        for b in o.get('boxes') or []:
            if b.get('frame', -1) != -1 and 'center' in b:
                veh.append(fp_box(b['center'], b['size'], b.get('R')))
    VT = STRtree(veh) if veh else None
    rdp = [Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0) for o in objs if 'poly' in o and str(o.get('category', '')).lower() in ('road', 'drivable') and len(o['poly']) >= 3]
    RT = STRtree(rdp) if rdp else None
    hits = []
    for i, o in enumerate(objs):
        cat = str(o.get('category', '')).lower()
        if cat in GROUND or cat in SOFT or any(t in cat for t in VEH) or str(o.get('id', '')).startswith(('nuscenes:', 'waymo:')) or str(o.get('kind', 'static')).lower() not in ('static', 'stuff', ''):
            continue
        sh = solid(o)
        if sh is None or sh[0].is_empty or sh[0].area <= 0:
            continue
        g, h = sh; why = []
        pole = cat in POLE or any(t in cat for t in ('pole', 'lamp', 'sign', 'signal'))
        if not pole and DA is not None and g.intersection(DA).area >= 0.5 * g.area:
            why.append('in_drivable')
        if g.intersects(EGO):
            why.append('ego_sweep')
        if VT is not None and any(veh[j].intersects(g) and veh[j].intersection(g).area > 0.02 for j in VT.query(g)):
            why.append('gt_vehicle')
        if pole and why and RT is not None and not any(rdp[j].contains(g.centroid) for j in RT.query(g)):
            why = []
        if why:
            hits.append(dict(i=i, id=o.get('id'), category=cat, h=round(h, 2), area=round(g.area, 2), why=why, xy=[round(v, 1) for v in g.centroid.coords[0]]))
    res = dict(key=a.key, label=a.label, n=len(hits), n_fix=sum(bool(set(h['why']) & {'in_drivable', 'ego_sweep'}) for h in hits), hits=hits[:40])
    if a.detect_only or not a.out:
        print(json.dumps(res)); return
    os.makedirs(a.out, exist_ok=True); rm = {h['i'] for h in hits if set(h['why']) & {'in_drivable', 'ego_sweep'}}
    S['objects'] = [o for i, o in enumerate(objs) if i not in rm]
    json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(res, open(f'{a.out}/m_road_pillar_log.json', 'w'), indent=1)
    print(json.dumps(dict(key=a.key, removed=len(rm))))
if __name__ == '__main__':
    main()
