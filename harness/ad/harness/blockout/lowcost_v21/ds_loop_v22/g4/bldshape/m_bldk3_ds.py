#!/usr/bin/env python
"""m_bldk3_ds (FREEZE6-3, FINAL_c RB2 fallback candidate): BLDKEEP K3 ONLY, code path of g4/bldkeep/m_bldkeep_ds.py (v4 017ee790) K3 block:
every lane block (bldrb_*, category building, with parts) clipped off the dynamic / human track boxes (VRU every box + 0.6 m, others every 3rd
box + 0.3 m) and the scene road surface (SC.road) with the frozen m_bldrebuild_ds.clip_entity; a block that cannot keep a part is dropped.
No hosts. General rule, gold never read (DS input boundary active).
CLI: m_bldk3_ds.py --in scene.json --out DIR --key K"""
import os
if __name__ == '__main__':
    import sys as _s
    _s.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _b
    _b.activate()
import argparse, json, os, sys
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, f'{D}/g4/bldkeep')
import m_bldkeep_ds as KP
import numpy as np, shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); ap.add_argument('--key', required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); key = a.key
Sc = json.load(open(a.inp)); log = dict(key=key, inp=a.inp, step='K3 only')
pre_c, X, GG = KP.evidence(Sc, key); Ld, GR, SC, Ec = pre_c
TRK = []
for o in Sc['objects']:
    if str(o.get('kind', '')).lower() in ('dynamic', 'human'):
        vru = str(o.get('kind', '')).lower() == 'human' or str(o.get('category', '')).lower() in KP.VRU
        for b in (o.get('boxes') or [])[::(1 if vru else 3)]:
            try:
                c0 = np.asarray(b['center'], float); sz = np.abs(np.asarray(b['size'], float)); Rm = np.asarray(b.get('R', np.eye(3)), float)
                h = sz / 2; cs = np.array([[x, y, 0] for x in (-h[0], h[0]) for y in (-h[1], h[1])]) @ Rm.T + c0
                TRK.append(shapely.MultiPoint([tuple(q[:2]) for q in cs]).convex_hull.buffer(0.6 if vru else 0.3))
            except Exception: pass
TRK = unary_union(TRK).buffer(0) if TRK else Polygon()
K3M = unary_union([g_ for g_ in (TRK, SC.road) if g_ is not None and not g_.is_empty]).buffer(0) if (not TRK.is_empty or not SC.road.is_empty) else Polygon()
nclip = 0
if not K3M.is_empty:
    objs = []
    for o in Sc['objects']:
        if str(o.get('id', '')).startswith('bldrb_') and o.get('category') == 'building' and o.get('parts'):
            o2 = KP.R.clip_entity(o, K3M, log)
            if o2 is None: log.setdefault('k3_track_drop', []).append(str(o.get('id'))); continue
            nclip += o2 is not o; o = o2
        objs.append(o)
    Sc['objects'] = objs
json.dump(Sc, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/k3_log.json', 'w'), indent=1, default=float)
print('m_bldk3_ds', key, 'dropped', len(log.get('k3_track_drop', [])))
