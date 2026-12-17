#!/usr/bin/env python3
"""m_footing_reland.py (r5.1 step 3, new file): after ground reconstruction, objects that touched the ground before the fix follow the ground change in z only.
Rule: objects whose bottom face was within TOL (0.3 m, slightly buried included) of the old ground get a rigid shift dz = new ground - old ground (same xy), keeping the original ground contact;
xy, size and orientation are never changed. Objects that were already floating (> TOL) or had no ground below them are left alone and listed. People (person/pedestrian/cyclist riders) are not moved (separate reland rule).
Dynamic objects: each per-frame box is judged/shifted separately; parts (world coordinates) shift by the middle frame's dz; lparts (box-local coordinates) move with the box.
  m_footing_reland.py --before OLD_scene.json --in NEW_scene.json --out OUTDIR
"""
import argparse, json, os, sys, copy
import numpy as np
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, MOD)
import _w1_ground as W
GROUND = {'terrain', 'road', 'sidewalk', 'curb', 'crosswalk', 'marking', 'parking', 'ground', 'other_ground', 'grass', 'driveway', 'lane_marking', 'ped_crossing'}
SKIP = {'person', 'pedestrian', 'people', 'rider', 'cyclist'}
TOL = 0.3; MIN_DZ = 0.03


def gobjs(s):
    return [o for o in s['objects'] if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height')
            and str(o.get('category', '')).lower() in GROUND - {'crosswalk', 'marking', 'lane_marking', 'ped_crossing'}]


def gz(top, x, y):
    """max ground top in a 1.5 m window (as the checks do): object footprint centre may sit on a seam"""
    off = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], float) * 0.75
    z = np.asarray(top(np.c_[x + off[:, 0], y + off[:, 1]]), float)
    return float(np.nanmax(z)) if np.isfinite(z).any() else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--before', required=True); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sb = json.load(open(a.before)); s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)
    t0 = W.top_sampler(gobjs(sb), res=0.5); t1 = W.top_sampler(gobjs(s), res=0.5)
    log = dict(moved=[], kept_floating=[], kept_no_ground=[], skipped_person=0)
    for o in s['objects']:
        cat = str(o.get('category', '')).lower()
        if o.get('kind') == 'stuff' or cat in GROUND: continue
        if cat in SKIP or o.get('body_pose') is not None: log['skipped_person'] += 1; continue
        if o.get('poly') and o.get('height'):                    # prisms such as buildings/walls
            P = np.asarray(o['poly'], float)
            if P.shape[1] < 3: continue
            x, y, zb = P[:, 0].mean(), P[:, 1].mean(), P[:, 2].min()
            g0, g1 = gz(t0, x, y), gz(t1, x, y)
            if g0 is None: log['kept_no_ground'].append(o['id']); continue
            if zb - g0 > TOL: log['kept_floating'].append([o['id'], cat, round(zb - g0, 2)]); continue
            if g1 is None or abs(g1 - g0) < MIN_DZ or zb - g0 < -TOL: continue
            d = g1 - g0
            o['poly'] = [[p[0], p[1], round(p[2] + d, 4)] for p in o['poly']]
            log['moved'].append([o['id'], cat, round(d, 3)]); continue
        bx = o.get('boxes') or []
        if not bx: continue
        dmid = None; moved = 0; mid = len(bx) // 2
        for i, b in enumerate(bx):
            c, sz = b.get('center'), b.get('size')
            if not (c and sz): continue
            zb = c[2] - sz[2] / 2; g0, g1 = gz(t0, c[0], c[1]), gz(t1, c[0], c[1])
            if g0 is None or g1 is None or zb - g0 > TOL or zb - g0 < -TOL or abs(g1 - g0) < MIN_DZ:
                if i == mid:
                    if g0 is None: log['kept_no_ground'].append(o['id'])
                    elif zb - g0 > TOL: log['kept_floating'].append([o['id'], cat, round(zb - g0, 2)])
                continue
            d = g1 - g0; b['center'] = [c[0], c[1], round(c[2] + d, 4)]; moved += 1
            if i == mid: dmid = d
        if dmid is not None and o.get('parts'):
            for p in o['parts']:
                if p.get('center'): p['center'] = [p['center'][0], p['center'][1], round(p['center'][2] + dmid, 4)]
        if moved: log['moved'].append([o['id'], cat, round(dmid, 3) if dmid is not None else None, moved])
    s.setdefault('fix_log', {})['m_footing_reland_v39'] = dict(moved=len(log['moved']), kept_floating=len(log['kept_floating']), kept_no_ground=len(log['kept_no_ground']), rule=f'grounded before (|bottom-old ground|<={TOL} m) -> z += new-old ground; xy/size/yaw unchanged')
    json.dump(s, open(f'{a.out}/scene.json', 'w'))
    json.dump(log, open(f'{a.out}/m_footing_reland_log.json', 'w'), indent=0)
    print(json.dumps(dict(moved=len(log['moved']), kept_floating=len(log['kept_floating']), kept_no_ground=len(log['kept_no_ground']), skipped_person=log['skipped_person'])))


if __name__ == '__main__':
    main()
