#!/usr/bin/env python3
"""pole_fix.py SCENE_IN VLM.jsonl SCENE_OUT (pole_v39 trial)
Only changes pole / traffic light objects, other objects unchanged. Applies templates from the targeted Qwen answer (rule-based):
- mast_arm: extend the pole to >= 7 m; horizontal arm (cyl d=0.22) at pole base + 5.6 m, direction = Qwen's image left/right -> -/+ that frame's camera horizontal right vector;
  length = clip(0.75 x nearest trajectory point distance in that direction, 4, 11) m; vertical signal heads 0.35x0.35x1.0 hang under the arm, three for L >= 8 (0.45/0.7/0.95), otherwise two (0.6/0.95).
- street_lamp: extend the pole to >= 7 m; 2.5 m arm at the top toward the trajectory side + a flat lamp-head box.
- Safeguards: a horizontal arm needs >= 2 different views (street lamps keep single-view, checked visually); the direction must be clear and consistent in every view; existing arms/heads are skipped (idempotent); only vertical main poles are accepted; zero direction / no trajectory ahead are skipped;
  provenance may be dict or str; NaN and output == input are refused before writing.
- Other answers change nothing. Direction disagreeing between the two images -> no arm.
The production path uses only Qwen answers + rules."""
import json, sys, numpy as np

def rot_z_to(d):
    d = np.asarray(d, float); d /= np.linalg.norm(d)
    up = np.array([0, 0, 1.]); x = np.cross(up, d)
    if np.linalg.norm(x) < 1e-6: x = np.array([1., 0, 0])
    x /= np.linalg.norm(x); y = np.cross(d, x)
    return np.stack([x, y, d], 1).tolist()  # columns = local x,y,z

def prov(o, msg):
    v = o.get('provenance')
    if isinstance(v, dict):
        k = v.get('pole_v39'); v['pole_v39'] = (k if isinstance(k, list) else ([k] if k else [])) + [msg]
    else: o['provenance'] = (str(v) + '; ' if v else '') + 'pole_v39: ' + msg

def finite(o): return all(np.all(np.isfinite(np.asarray(p.get(k), float))) for p in o['parts'] for k in ('center', 'size'))

def cyl(c, dia, L, R=None, role=None):
    p = dict(shape='cyl', center=[float(v) for v in c], size=[dia, dia, float(L)], R=R or np.eye(3).tolist(), axis=2)
    if role: p['role'] = role
    return p

def box(c, s, R=None, rgb=None, role=None):
    p = dict(shape='box', center=[float(v) for v in c], size=[float(v) for v in s], R=R or np.eye(3).tolist())
    if rgb: p['rgb'] = rgb
    if role: p['role'] = role
    return p

def boxes_to_parts(o):
    """Static pole in v03_replay format (no parts, has boxes with frame=-1) -> one vertical cyl part; returns None if not in this format."""
    if o.get('parts') or 'boxes' not in o: return None
    import ast
    b = o['boxes']
    try: b = ast.literal_eval(b) if isinstance(b, str) else b
    except Exception: return None
    st = [x for x in (b or []) if isinstance(x, dict) and x.get('frame') == -1 and x.get('center') is not None and x.get('size') is not None]
    if len(st) != 1: return None
    x = st[0]; s = [float(v) for v in x['size']]
    R = x.get('R') or [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    return [dict(shape='cyl', center=[float(v) for v in x['center']], size=[max(s[0], s[1])] * 2 + [s[2]], R=R, axis=2, role='pole', rgb=[0.3, 0.3, 0.32])]

def main(sin, vlm, sout):
    S = json.load(open(sin)); A = {}
    for l in open(vlm):
        if l.strip(): r = json.loads(l); A[r['id']] = r
    T = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S['frames']])
    n = dict(arm=0, lamp=0, skip_dir=0, dup=0, skip_view=0, skip_geom=0, skip_done=0)
    # poles that already have an arm also count in the 6 m dedup (a rerun does not add a second arm to a neighboring pole)
    armed = [np.asarray(next(q['center'][:2] for q in o['parts'] if q.get('shape') == 'cyl'), float) for o in S['objects']
             if any(p.get('role') == 'mast_arm' for p in (o.get('parts') or [])) and any(q.get('shape') == 'cyl' for q in o['parts'])]
    if len(T) == 0: T = np.zeros((0, 3))
    conv = {}
    for o in S['objects']:
        if o.get('category') in ('pole', 'traffic light', 'traffic_light') and not o.get('parts') and o.get('id') in A:
            bp = boxes_to_parts(o)
            if bp: o['parts'] = bp; conv[o['id']] = o
    for o in S['objects']:
        r = A.get(o.get('id'))
        if not r or o.get('category') not in ('pole', 'traffic light', 'traffic_light') or not o.get('parts'): continue
        if len(T) == 0: continue
        # already has an arm / lamp head (rerun or present upstream): do not add again (idempotent)
        if any(p.get('role') in ('mast_arm', 'signal_head', 'lamp_arm', 'lamp_head') for p in o['parts']): n['skip_done'] += 1; continue
        cy = [p for p in o['parts'] if p.get('shape') == 'cyl' and p.get('center') is not None and p.get('size') is not None]
        if not cy: continue
        sh = cy[0]
        # only vertical main poles (local z close to world z); tilted / horizontal cylinders are skipped
        Rp = np.asarray(sh.get('R') or np.eye(3), float)
        if sh.get('axis', 2) != 2 or abs(Rp[2, 2]) < 0.98: n['skip_geom'] += 1; continue
        c = np.asarray(sh['center'], float); h = float(sh['size'][2]); z0 = c[2] - h / 2
        if not (np.all(np.isfinite(c)) and h > 0): n['skip_geom'] += 1; continue
        xy = c[:2]
        def grow(hmin):
            nonlocal h
            if h < hmin:
                h = hmin; sh['center'] = [float(c[0]), float(c[1]), float(z0 + h / 2)]; sh['size'][2] = float(h)
        if r['ans'] in ('mast_arm',):
            # an arm needs two different valid views (street lamps allow a single view: single-view lamps in 4 segments such as 10793 were checked visually against the photos)
            if len(set(r.get('frames') or [])) < 2: n['skip_view'] += 1; continue
            lr = r.get('arm_lr') or []
            # every view must give a clear and consistent left/right; do not drop unclear views and continue (avoids direction/frame mismatch)
            if len(lr) < 2 or any(x not in ('left', 'right') for x in lr) or len(set(lr)) > 1: n['skip_dir'] += 1; continue
            if any(np.linalg.norm(xy - q) < 6 for q in armed): n['dup'] += 1; continue
            armed.append(xy.copy())
            fi = r['frames'][0]; C = np.asarray(S['frames'][fi]['c2w'], float)[:3, :3]
            rg = C[:, 0].copy(); rg[2] = 0
            if np.linalg.norm(rg) < 1e-3: n['skip_geom'] += 1; continue
            rg /= np.linalg.norm(rg)
            d = -rg if lr[0] == 'left' else rg
            # nearest trajectory point along direction d
            v = T[:, :2] - xy; t = v @ d[:2]; perp = np.abs(v @ np.array([-d[1], d[0]]))
            m = t > 0
            if not m.any(): n['skip_geom'] += 1; continue   # no trajectory in the arm direction: direction doubtful, do not add
            tt = float(t[m][np.argmin(perp[m])])
            L = float(np.clip(0.75 * tt, 4, 11))
            grow(7.0); za = z0 + 5.6
            dd = np.array([d[0], d[1], 0.]); R = rot_z_to(dd)
            o['parts'].append(cyl(np.array([xy[0], xy[1], za]) + dd * L / 2, 0.22, L, R, role='mast_arm'))
            for f in ((0.45, 0.7, 0.95) if L >= 8 else (0.6, 0.95)):
                # lamp head vertical (long side 1.0 along world z), top face = arm bottom za-0.11, hanging on the arm, not floating
                q = np.array([xy[0], xy[1], za - 0.11 - 0.5 + 0.01]) + dd * L * f
                o['parts'].append(box(q, [0.35, 0.35, 1.0], rgb=[0.12, 0.12, 0.12], role='signal_head'))
            prov(o, f"mast arm {L:.1f} m from Qwen ({r['ans']},{lr[0]})")
            n['arm'] += 1
        elif r['ans'] == 'street_lamp':
            grow(7.0); zt = z0 + h
            j = np.argmin(np.linalg.norm(T[:, :2] - xy, axis=1)); d = T[j, :2] - xy
            if np.linalg.norm(d) < 0.3: n['skip_geom'] += 1; continue
            d = d / np.linalg.norm(d)
            dd = np.array([d[0], d[1], 0.])
            o['parts'].append(cyl(np.array([xy[0], xy[1], zt - 0.1]) + dd * 1.25, 0.1, 2.5, rot_z_to(dd), role='lamp_arm'))
            o['parts'].append(box(np.array([xy[0], xy[1], zt - 0.2]) + dd * 2.5, [0.7, 0.3, 0.15], R=rot_z_to(dd), rgb=[0.3, 0.3, 0.32], role='lamp_head'))
            prov(o, "street lamp head from Qwen")
            n['lamp'] += 1
    # poles converted from boxes format: restore if nothing was added (original object unchanged); if something was added keep boxes and add parts (the renderer needs boxes; parts-format poles carry boxes too)
    for oid, o in conv.items():
        if len(o['parts']) == 1 and abs(o['parts'][0]['size'][2] - float(boxes_to_parts(dict(o, parts=None))[0]['size'][2])) < 1e-6:
            del o['parts']
        else:
            prov(o, 'added parts to v03 boxes pole (boxes kept like other parts-format poles)')
    import os
    if os.path.realpath(sout) == os.path.realpath(sin): raise SystemExit('refuse: output == input')
    bad = [o.get('id') for o in S['objects'] if o.get('parts') and not finite(o)]
    if bad: raise SystemExit(f'refuse: non-finite parts {bad[:5]}')
    json.dump(S, open(sout + '.new', 'w'), allow_nan=False)
    os.replace(sout + '.new', sout)
    print(sin.split('/')[-2], n)

if __name__ == '__main__': main(*sys.argv[1:4])
