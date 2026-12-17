#!/usr/bin/env python3
"""palm2.py IN OUT (rule template, no LLM)
All trees whose category contains 'palm' are replaced with the new palm template: trunk (trunk foot connected to crown center) + small crown-center sphere + 10 drooping long fronds (thin long boxes, droop 38 +/- 10 deg,
frond length = clip(0.38H, 2.2, 5.0) m, width 0.55 m, thickness 0.08 m); skip if already palm2 (idempotent), skip if crown center deviates from trunk foot by >0.5H; height/position follow the original object (trunk foot = bottom of trunk cyl, top = crown top).
The old template "thin pole topped by a flat disk" (lollipop / small flat disk) is the main error cause for palms."""
import json, sys, os, math, numpy as np

def Rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def Ry(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def palm_parts(foot, top, xy):
    H = top - foot[2]
    L = float(np.clip(0.38 * H, 2.2, 5.0)); hub = np.array([xy[0], xy[1], top - 0.25 * L])
    P = []
    # trunk connects trunk foot to crown center (may be tilted), both ends attached
    v = hub - np.asarray(foot, float); h = float(np.linalg.norm(v)); z = v / h
    x = np.cross([0, 0, 1.], z); x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1., 0, 0]); y = np.cross(z, x)
    P.append(dict(shape='cyl', center=((np.asarray(foot, float) + hub) / 2).tolist(),
                  size=[float(np.clip(.02 * H + .2, .25, .45))] * 2 + [h], R=np.stack([x, y, z], 1).tolist(), axis=2, role='trunk', rgb=[.42, .33, .24]))
    P.append(dict(shape='sph', center=hub.tolist(), size=[0.9, 0.9, 0.9], R=np.eye(3).tolist(), role='crown', rgb=[.27, .45, .25]))
    rng = np.random.default_rng(int(abs(xy[0] * 1000 + xy[1] * 7)) % 2**32)
    for i in range(10):
        az = 2 * math.pi * i / 10 + rng.uniform(-.2, .2); droop = math.radians(38 + rng.uniform(-10, 10))
        R = Rz(az) @ Ry(droop)            # local x axis = frond direction (horizontal outward then drooping)
        d = R[:, 0]; c = hub + d * (L / 2)
        P.append(dict(shape='box', center=c.tolist(), size=[L, 0.55, 0.08], R=R.tolist(), role='frond', rgb=[.27, .45, .25]))
    return P

def main(fi, fo):
    S = json.load(open(fi)); n = 0
    for o in S['objects']:
        if 'palm' not in str(o.get('category', '')).lower() or not o.get('parts'): continue
        if any(p.get('role') == 'frond' for p in o['parts']): continue   # already palm2: idempotent, do not shrink again
        if any(p.get('center') is None or p.get('size') is None for p in o['parts']): continue
        tr = [p for p in o['parts'] if p.get('shape') == 'cyl']
        if not tr: continue
        t = tr[0]; c = np.asarray(t['center'], float); foot = c - [0, 0, t['size'][2] / 2]
        top = max(float(np.asarray(p['center'])[2] + p['size'][2] / 2) for p in o['parts'])
        cr = [p for p in o['parts'] if p.get('role') == 'crown' or p.get('shape') in ('ell', 'sph')]
        xy = np.asarray(cr[0]['center'][:2], float) if cr else c[:2]
        if not (np.isfinite(top) and np.all(np.isfinite(foot)) and np.all(np.isfinite(xy))) or top - foot[2] < 3: continue
        if np.linalg.norm(xy - foot[:2]) > 0.5 * (top - foot[2]): continue   # crown center too far from trunk foot: suspicious data, skip
        o['parts'] = palm_parts(foot, top, xy)
        pv = o.get('provenance')
        if isinstance(pv, dict): pv['tree_v39'] = 'palm2 frond template'
        else: o['provenance'] = (str(pv) + '; ' if pv else '') + 'tree_v39: palm2 frond template'
        n += 1
    if os.path.realpath(fo) == os.path.realpath(fi): raise SystemExit('refuse: output == input')
    json.dump(S, open(fo + '.new', 'w'), allow_nan=False); os.replace(fo + '.new', fo)
    print(os.path.basename(os.path.dirname(fi)), 'palm2', n)

if __name__ == '__main__': main(*sys.argv[1:3])
