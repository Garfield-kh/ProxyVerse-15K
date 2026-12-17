#!/usr/bin/env python3
"""chain_guard.py MODE PREV OUT LOG  (chain_v40 chain guard; modify OUT in place: write .new then mv; do not modify any repair script)
MODE
  tree_move : after tree species template swap (m_v37), trees whose trunk moved horizontally >3 m are reverted to previous version.
              Reason: v6 had trees with crown-trunk offset >8 m (two trees merged into one); m_v37 template put trunk at crown center -> trunk moved into middle of intersection (nus 0057 rbF_tree_0063 moved 7.9 m).
              treegeo already leaves d>8 m unchanged; use the same convention here.
  cone_dyn  : if the footprint of a roadside cone / lane divider (object added in this step) intersects the oriented dynamic vehicle/person box in any frame -> delete this added object.
              Reason: rs R2 checks only static entities; LiDAR-accumulated cones can overlap a car that passed in some frame.
"""
import json, sys, os, numpy as np
from shapely.geometry import Polygon, Point

def trunk_xy(o):
    for p in (o.get('parts') or []):
        if p.get('shape') == 'cyl' or 'trunk' in str(p.get('role', '')):
            return np.asarray(p['center'], float)[:2]
    return None

def rect(c, s, R):
    R = np.asarray(R if R is not None else np.eye(3), float); c = np.asarray(c, float); h = np.asarray(s, float) / 2
    pts = [c + R @ np.array([sx * h[0], sy * h[1], 0]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return Polygon([(p[0], p[1]) for p in pts])

def main(mode, prev, out, logp):
    raw = open(out, 'rb').read(); had_nan = (b'NaN' in raw)
    A = json.load(open(prev)); B = json.loads(raw)
    KA = {}
    for o in A['objects']: KA.setdefault(o.get('id'), o)
    log = dict(mode=mode, reverted=[], removed=[])
    if mode == 'tree_move':
        objs = []
        for o in B['objects']:
            a = KA.get(o.get('id'))
            if a is not None and 'tree' in str(o.get('category', '')) + str(o.get('id', '')):
                ta, tb = trunk_xy(a), trunk_xy(o)
                if ta is not None and tb is not None and np.linalg.norm(tb - ta) > 3.0:
                    log['reverted'].append([o['id'], round(float(np.linalg.norm(tb - ta)), 2)]); objs.append(a); continue
            objs.append(o)
        B['objects'] = objs
    elif mode == 'cone_dyn':
        dyn = []
        for o in B['objects']:
            if o.get('kind') != 'dynamic': continue
            for b in (o.get('boxes') or []):
                if isinstance(b, dict) and b.get('center') is not None and b.get('size') is not None:
                    dyn.append((o['id'], rect(b['center'], b['size'], b.get('R'))))
        objs = []
        for o in B['objects']:
            if o.get('id') not in KA and str(o.get('id', '')).startswith('rs_'):
                bb = [b for b in (o.get('boxes') or []) if isinstance(b, dict) and b.get('frame') == -1]
                if bb:
                    fp = rect(bb[0]['center'], bb[0]['size'], bb[0].get('R')).buffer(0.1)
                    hit = next((i for i, P in dyn if P.intersects(fp)), None)
                    if hit: log['removed'].append([o['id'], hit]); continue
            objs.append(o)
        B['objects'] = objs
    else:
        sys.exit('unknown mode')
    if log['reverted'] or log['removed']:
        json.dump(B, open(out + '.new', 'w'), allow_nan=had_nan); os.replace(out + '.new', out)
    json.dump(log, open(logp + '.new', 'w'), indent=1); os.replace(logp + '.new', logp)
    print(mode, len(log['reverted']), len(log['removed']))

if __name__ == '__main__':
    main(*sys.argv[1:5])
