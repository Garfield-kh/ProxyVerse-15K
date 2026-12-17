#!/usr/bin/env python
"""m_assembly_comove_ds (GROUNDFIX-2; generic, no scene ids).  Class: a ground rebuild re-lands a pole (and the parts reland moves with
it, e.g. its arm) by dz, but assembly parts reland does not carry (traffic-light heads '<pole>_head*', signs '<pole>_sign*', ...) stay at the
old height -> floating / buried heads (registry D31 light_assembly).  Fix: for every pole-like root whose box z changed vs REF by |dz| > 2 cm,
mode keep (default, = RELAND v7 rule 'pole keeps its measured height, only the foot is stretched'): the root's top and every
'<root id>_*' part are restored to their REF heights and the root's foot is extended / shortened to the re-landed bottom (so the arm stays on
its LiDAR line, D64, and heads stay on the arm, D31); mode move: parts that did not move get the root's dz.  Scene geometry
only (scene + its own lane input), no data inputs.
  python m_assembly_comove_ds.py --in CAND --ref LANE_IN --out OUTDIR"""
import argparse, json, os, copy
ROOT_CATS = {'pole', 'signal pole', 'traffic light pole', 'street light', 'lamp', 'lamp post', 'sign pole'}
def bz(o):
    b = o.get('boxes') or []
    return float(b[0]['center'][2]) if b and 'center' in b[0] else None
def shift(o, dz):
    for b in o.get('boxes') or []:
        if 'center' in b: b['center'][2] = float(b['center'][2]) + dz
    if isinstance(o.get('poly'), list):
        o['poly'] = [[p[0], p[1], p[2] + dz] if len(p) > 2 else p for p in o['poly']]
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--ref', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--mode', default=os.environ.get('CM_MODE', 'keep'))
a = ap.parse_args(); s = json.load(open(a.inp)); r = json.load(open(a.ref)); os.makedirs(a.out, exist_ok=True)
R = {o['id']: o for o in r['objects']}; S = {o['id']: o for o in s['objects']}; log = dict(module='m_assembly_comove_ds', moved=[])
for rid, o in S.items():
    if str(o.get('category', '')).lower() not in ROOT_CATS or rid not in R: continue
    z1, z0 = bz(o), bz(R[rid])
    if z1 is None or z0 is None or abs(z1 - z0) <= 0.02: continue
    dz = z1 - z0
    if a.mode == 'keep':
        b1, b0 = o['boxes'][0], R[rid]['boxes'][0]
        if len(b1.get('size', [])) < 3 or len(b0.get('size', [])) < 3: continue
        top = z0 + b0['size'][2] / 2; bot = z1 - b1['size'][2] / 2
        if top - bot < 0.5: continue
        b1['center'][2] = (top + bot) / 2; b1['size'][2] = top - bot
        log['moved'].append([rid, 'foot', round(dz, 3)])
        for cid, c in S.items():
            if cid.startswith(rid + '_') and cid in R and bz(c) is not None and bz(R[cid]) is not None and abs(bz(c) - bz(R[cid])) > 0.005:
                d2 = bz(R[cid]) - bz(c); shift(c, d2); log['moved'].append([cid, round(d2, 3)])
        continue
    for cid, c in S.items():
        if not cid.startswith(rid + '_') or cid not in R: continue
        c1, c0 = bz(c), bz(R[cid])
        if c1 is None or c0 is None or abs(c1 - c0) > 0.005: continue
        shift(c, dz); log['moved'].append([cid, round(dz, 3)])
json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/comove_log.json', 'w'), indent=1); print(json.dumps(log)[:400])
