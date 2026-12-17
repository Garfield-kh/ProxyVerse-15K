

import argparse, json, os, re, sys
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/pole'))
import m_pole_ds as MP
from shapely.geometry import Polygon, MultiPoint
VEG = re.compile(r'tree|palm|shrub|bush|hedge|veg|plant|grass', re.I)
GROUND = re.compile(r'road|lane|ground|terrain|sidewalk|walk|curb|kerb|marking|paint|crosswalk|parking|drivable', re.I)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); S = json.load(open(a.inp)); log = dict(removed=[], kept=[])
    stand = []
    for o in S['objects']:
        c = str(o.get('category', ''))
        if str(o.get('kind', '')).lower() in ('dynamic', 'human') or VEG.search(c) or GROUND.search(c):
            continue
        if 'poly' in o and o.get('height'):
            try:
                stand.append(Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0.1))
            except Exception:
                pass
        for p in o.get('parts') or []:
            stand.append(MultiPoint([tuple(x) for x in np.asarray(MP.corners(p))[:, :2]]).convex_hull.buffer(0.1))
    C = MP.Ctx(S, a.key)
    roads = []
    for o in S['objects']:
        if 'poly' in o and re.search(r'^road$|road', str(o.get('category', ''))) and 'plinth' not in json.dumps(o.get('provenance', '')):
            P = np.asarray(o['poly'], float)
            if P.shape[1] > 2:
                try:
                    roads.append((Polygon(P[:, :2]).buffer(0), float(np.median(P[:, 2]))))
                except Exception:
                    pass
    from shapely.strtree import STRtree
    RT = STRtree([r[0] for r in roads]) if roads else None

    def rz(g):
        if RT is None:
            return None
        zs = [roads[j][1] for j in RT.query(g.buffer(3.0))]
        return float(np.median(zs)) if zs else None
    keep = []
    for o in S['objects']:
        pv = o.get('provenance'); note = json.dumps(pv) if pv is not None else ''
        if 'poly' in o and 'kerb plinth under a standing object' in note:
            g = Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)
            if not any(g.intersects(s) for s in stand):

                P = np.asarray(o['poly'], float); z = rz(g)
                if z is None:
                    z = float(np.median(C.ground(P[:, :2])))
                P[:, 2] = z; o = dict(o, poly=P.round(3).tolist(), category='road', thickness=o.get('thickness', 0.3))
                o['provenance'] = dict(module='m_plinth_orphan_ds', note='orphan kerb plinth levelled into the road surface', orig=pv)
                log['removed'].append(o.get('id'))
            log['kept'].append(o.get('id'))
        keep.append(o)
    S['objects'] = keep; os.makedirs(a.out, exist_ok=True)
    json.dump(S, open(a.out + '/scene.json.tmp', 'w')); os.replace(a.out + '/scene.json.tmp', a.out + '/scene.json')
    json.dump(log, open(a.out + '/plinth_log.json', 'w'), indent=1)
    print(json.dumps(dict(key=a.key, removed=len(log['removed']), kept=len(log['kept']))))

if __name__ == '__main__':
    main()
