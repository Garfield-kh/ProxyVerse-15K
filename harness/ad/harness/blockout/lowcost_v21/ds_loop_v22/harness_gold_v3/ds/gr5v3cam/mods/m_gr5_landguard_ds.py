#!/usr/bin/env python
"""m_gr5_landguard_ds (G14-gr5; generic, no scene ids).  Guard after m_ground_reland: a static entity that reland LOWERED onto
the rebuilt ground, and whose new bottom then lies further below the ground SURFACE under its foot (topmost ground slab containing the xy,
fixlib_v2._ground_surface_z = the same surface rule as the D62 op; else the LiDAR ground p10 of f16_ground.LidarGround) than before by more than DROP_TOL m and ends more than BELOW_TOL m below it, is restored to its
pre-reland pose (the rebuilt slab there is wrong, not the entity; class seen: tree trunk pulled 1 m into a pit of the rebuilt field ->
registry D62 BELOW_GROUND).  Raised / unmoved entities and entities without LiDAR ground are untouched.  No check is loosened.
  python m_gr5_landguard_ds.py --in RELANDED/scene.json --pre CARRY/scene.json --key KEY --out OUTDIR"""
import argparse, json, os, sys
import numpy as np
F16 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
sys.path.insert(0, F16)
import f16_ground as FG
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2'))
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'))
import fixlib_v2 as FX
DROP_TOL = 0.3; BELOW_TOL = 0.5


def bottom(o):
    best = None
    for p in FG._static_prims(o):
        c, s, R = np.asarray(p['c'], float), np.asarray(p['s'], float), np.asarray(p.get('R', np.eye(3)), float)
        z = float(c[2] - 0.5 * np.abs(R[2, :]) @ np.abs(s))
        if best is None or z < best[0]:
            best = (z, c[:2])
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--pre', required=True)
    ap.add_argument('--key', required=True); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.inp)); pre = {str(o.get('id')): o for o in json.load(open(a.pre))['objects']}
    L = FG.LidarGround(a.key); log = dict(restored=[], checked=0)
    out = []
    for o in S['objects']:
        q = pre.get(str(o.get('id')))
        if q is not None and str(o.get('kind', '')).lower() == 'static' and o != q:
            try:
                b1, b0 = bottom(o), bottom(q)
            except Exception:
                b1 = b0 = None
            if b1 and b0 and b1[0] < b0[0] - 1e-3:
                log['checked'] += 1
                g = FX._ground_surface_z(S, b0[1]); g = L.lg(b0[1]) if g is None else g
                if g is not None and (g - b1[0]) > BELOW_TOL and (g - b1[0]) > (g - b0[0]) + DROP_TOL:
                    log['restored'].append(dict(id=o.get('id'), z_pre=round(b0[0], 2), z_rl=round(b1[0], 2), lidar=round(g, 2)))
                    out.append(q); continue
        out.append(o)
    S['objects'] = out
    json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_gr5_landguard_log.json', 'w'), indent=1)
    print(json.dumps(dict(checked=log['checked'], restored=len(log['restored']))))


if __name__ == '__main__':
    import sys as _ds_boundary_sys
    _ds_boundary_sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
    main()
