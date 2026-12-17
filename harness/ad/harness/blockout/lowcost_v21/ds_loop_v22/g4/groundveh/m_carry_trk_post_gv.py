#!/usr/bin/env python
"""m_carry_trk_post_gv (GROUNDVEH): Waymo GR5 lanes -- run the lane's own m_gr5_carry_ds.py CLI unchanged, then redo ONLY the
GT-track box shift with the contact rule of m_ground_carry_trk_gv (old ground > CONTACT_TOL above the box bottom = not the contact
surface -> the box keeps its measured height; only hovering over the new ground is landed to TRACK_FLOAT).  Non-track entities = the
original module's output, untouched.  The carry module's track branch is independent of the rest (same code as m_ground_carry_ds).
  python m_carry_trk_post_gv.py --mod M/m_gr5_carry_ds.py --in GFIX/scene.json --ref IN --out OUTDIR"""
import argparse, json, os, subprocess, sys, importlib.util
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--mod', required=True); ap.add_argument('--in', dest='inp', required=True)
ap.add_argument('--ref', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
r = subprocess.run([sys.executable, a.mod, '--in', a.inp, '--ref', a.ref, '--out', a.out], stdin=subprocess.DEVNULL)
if r.returncode != 0:
    sys.exit(r.returncode)
spec = importlib.util.spec_from_file_location('gr5carry', a.mod); GC = importlib.util.module_from_spec(spec); spec.loader.exec_module(GC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m_ground_carry_trk_gv import CONTACT_TOL
G, FG = GC.G, GC.FG
pre = json.load(open(a.inp)); S = json.load(open(f'{a.out}/scene.json')); ref = json.load(open(a.ref))
keep = {str(o.get('id')): [list(b['center']) for b in (o.get('boxes') or []) if 'center' in b] for o in pre['objects'] if FG.track(o) and not G.is_flat_poly(o)}
Rn, Ro = GC.ground(S), GC.ground(ref); n_c = n_nc = n_mv = n_land = 0
for o in S['objects']:
    if not (FG.track(o) and not G.is_flat_poly(o)) or str(o.get('id')) not in keep:
        continue
    bs = [b for b in o.get('boxes') or [] if 'center' in b]; c0s = keep[str(o.get('id'))]
    if not bs or len(bs) != len(c0s):
        continue
    for b, c0 in zip(bs, c0s):
        b['center'] = list(c0)
    C = np.array([b['center'][:2] for b in bs], float); go, gn = Ro.ground_z(C), Rn.ground_z(C)
    for b, a0, a1 in zip(bs, go, gn):
        if not (np.isfinite(a0) and np.isfinite(a1)) or abs(a1 - a0) > GC.MAX_DZ:
            continue
        bot = b['center'][2] - abs(float(b['size'][2])) / 2 if 'size' in b else None
        gap = (bot - a0) if bot is not None else 0.0
        if bot is None or gap >= -CONTACT_TOL:
            dz = float(a1 - a0) - max(0.0, gap - GC.TRACK_FLOAT); n_c += 1
        else:
            dz = -max(0.0, (bot - a1) - GC.TRACK_FLOAT); n_nc += 1; n_land += int(dz < -0.005)
        if abs(dz) > 0.005:
            b['center'] = [b['center'][0], b['center'][1], b['center'][2] + dz]; n_mv += 1
os.replace(f'{a.out}/scene.json', f'{a.out}/scene_carry_orig.json')
json.dump(S, open(f'{a.out}/scene.json', 'w'))
lp = f'{a.out}/m_ground_carry_log.json'; log = json.load(open(lp)) if os.path.exists(lp) else {}
log['track_boxes'] = n_mv; log['gv_track'] = dict(rule='GROUNDVEH contact/no-contact (post)', contact_tol=CONTACT_TOL, contact=int(n_c), no_contact=int(n_nc), no_contact_landed=int(n_land))
json.dump(log, open(lp, 'w'), indent=1); print(json.dumps(log['gv_track']))
