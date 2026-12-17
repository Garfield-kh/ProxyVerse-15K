#!/usr/bin/env python3
"""sign_fix.py SCENE_IN SCENE_OUT [KEY] (pole_v39 trial, rule-based, no large model)
Only changes the traffic_sign class:
1) block sign (both horizontal sides > 0.4 m) -> thin sign plate: thickness 0.06, width = largest horizontal side clamped to [0.5,1.2], height = min(height,1.0), top aligned to the original box top, plate normal toward the nearest trajectory point;
2) plate bottom > 0.5 m above ground and no pole within 0.6 m -> add a d=0.07 gray pole down to the ground.
Ground height: 5th percentile of staging points.npz within a 1.5 m radius (no LiDAR points -> nearest trajectory camera height - 1.9 m)."""
import json, sys, os, numpy as np
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging/')

def rot_face(n):
    n = np.array([n[0], n[1], 0.]); n /= np.linalg.norm(n)   # caller guarantees |n| >= 0.3
    up = np.array([0, 0, 1.]); x = n; y = np.cross(up, x); y /= np.linalg.norm(y)
    return np.stack([x, y, up], 1).tolist()  # local x = normal (thickness direction)

def prov(o, msg):
    v = o.get('provenance')
    if isinstance(v, dict):
        k = v.get('pole_v39'); v['pole_v39'] = (k if isinstance(k, list) else ([k] if k else [])) + [msg]
    else: o['provenance'] = (str(v) + '; ' if v else '') + 'pole_v39: ' + msg

def main(sin, sout, key=None):
    S = json.load(open(sin)); key = key or os.path.basename(os.path.dirname(sin))
    T = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S['frames']])
    P = None; pf = ST + key + '/materials/points.npz'
    if os.path.exists(pf):
        P = np.load(pf)['P']; from scipy.spatial import cKDTree; KT = cKDTree(P[:, :2])
    def ground(xy):
        if P is not None:
            ii = KT.query_ball_point(xy, 1.5)
            if len(ii) >= 10: return float(np.percentile(P[ii, 2], 5))
        return None   # no trustworthy ground evidence -> do not add a pole
    if len(T) == 0: raise SystemExit('refuse: no frames')
    poles = [np.asarray(o['parts'][0]['center'][:2], float) for o in S['objects'] if o.get('category') in ('pole', 'traffic light', 'traffic_light') and o.get('parts') and o['parts'][0].get('center') is not None]
    n = dict(cube=0, post=0, kept=0)
    for o in S['objects']:
        if o.get('category') != 'traffic_sign' or not o.get('parts'): continue
        bx = [p for p in o['parts'] if p.get('shape') == 'box']
        if len(bx) != 1 or len(o['parts']) != 1: n['kept'] += 1; continue
        p = bx[0]; c = np.asarray(p['center'], float); s = np.asarray(p['size'], float); R = np.asarray(p.get('R') or np.eye(3), float)
        # only vertical signs (local z ~ world z); tilted ones and bad values are skipped
        if abs(R[2, 2]) < 0.98 or not (np.all(np.isfinite(c)) and np.all(s > 0)): n['kept'] += 1; continue
        hx = np.abs(R[:2, :2] @ s[:2])  # approximate world horizontal span
        xy = c[:2]; top = c[2] + s[2] / 2
        j = np.argmin(np.linalg.norm(T[:, :2] - xy, axis=1)); nrm = T[j, :2] - xy
        if min(s[0], s[1]) > 0.4 and np.linalg.norm(nrm) >= 0.3:
            w = float(np.clip(max(s[0], s[1]), 0.5, 1.2)); h = float(min(s[2], 1.0))
            p['center'] = [float(xy[0]), float(xy[1]), float(top - h / 2)]; p['size'] = [0.06, w, h]; p['R'] = rot_face(nrm)
            p['rgb'] = [0.9, 0.9, 0.88]; p['role'] = 'face'
            prov(o, 'GT cube -> thin panel')
            n['cube'] += 1
        pc = np.asarray(p['center'], float); bot = pc[2] - p['size'][2] / 2; g = ground(xy)
        if g is not None and bot - g > 0.5 and not any(np.linalg.norm(xy - q) < 0.6 for q in poles):
            L = bot - g + 0.05
            o['parts'].append(dict(shape='cyl', center=[float(xy[0]), float(xy[1]), float(g + L / 2)], size=[0.07, 0.07, float(L)], R=np.eye(3).tolist(), axis=2, rgb=[0.3, 0.3, 0.32], role='post'))
            prov(o, f'post to ground {g:.2f}')
            n['post'] += 1
    if os.path.realpath(sout) == os.path.realpath(sin): raise SystemExit('refuse: output == input')
    json.dump(S, open(sout + '.new', 'w'), allow_nan=False); os.replace(sout + '.new', sout)
    print(key, n)

if __name__ == '__main__': main(*sys.argv[1:4])
