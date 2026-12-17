#!/usr/bin/env python
"""m_float_land_ds (G13-ports): DS port of gold GR3 m_float_land.py.
Class D15 float_parts after the ground rebuild: a fixed standing structure (trunk, pole, post ...) stands on the rendered ground, but the
measured LiDAR ground under it is lower, so it "floats" against the measurement.
Gold measured the float against the evaluator's dense ground (registry Ctx: v2far/_adref) -- not an allowed DS input.  The DS port measures
it against the staging LiDAR ground (ghost-filtered ground classes, m_ground_rebuild_ds.lidar_ground = the same returns the DS rebuild uses):
P30 of the returns within R_REF of the lowest primitive's centre / footprint corners (>= N_REF returns), max over the samples (as the
detector samples it).  The fix is gold's unchanged: the lowest upright box / cyl part is extended DOWN (top fixed, nothing visible above the
rendered ground changes) to TARGET above that reference, only for primitives standing on the rendered ground (<= GROUNDED), never more than
MAX_BURY below the rendered ground.  Ellipsoids / crowns / vehicles / people are not touched.
  python m_float_land_ds.py --in scene.json --key KEY --out OUTDIR
"""
import os
if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import argparse, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
for _p in ((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'),):
    if _p not in sys.path:
        sys.path.insert(1, _p)
import m_ground_rebuild_ds as RB
GC_DIR = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks')
sys.path.insert(0, GC_DIR)
import gclib as G

LIFT = 0.5; TARGET = 0.25; GROUNDED = 2.5; MAX_BURY = 1.0; R_REF = 1.0; N_REF = 5
STANDING = ('tree', 'palm', 'pole', 'lamp', 'light', 'post', 'column', 'pillar', 'sign', 'bollard', 'hydrant', 'trunk', 'mast')


def lowest_prim(o):
    lst = o.get('parts') or ([b for b in o.get('boxes') or [] if b.get('frame', -1) == -1] or (o.get('boxes') or [])[:1])
    best = None
    for p in lst:
        if 'center' not in p or 'size' not in p:
            continue
        Rm = np.asarray(p.get('R', np.eye(3)), float); c = np.asarray(p['center'], float); sz = np.abs(np.asarray(p['size'], float))
        H = 0.5 * (np.abs(Rm) @ sz); b = c[2] - H[2]
        if best is None or b < best[0]:
            best = (b, c, H, float(np.prod(sz)))
    return best


def floating_ds(s, X, kd):
    out = []
    for oi, o in enumerate(s['objects']):
        c = str(o.get('category', '')).lower()
        if str(o.get('kind', '')).lower() != 'static' or not any(t in c for t in STANDING):
            continue
        lp = lowest_prim(o)
        if lp is None or lp[3] < 0.05:
            continue
        b, C, H, _ = lp; cx, cy = C[:2]; hx, hy = H[:2]
        S = np.array([[cx, cy], [cx - hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy], [cx + hx, cy - hy]])
        g = []
        for idx in kd.query_ball_point(S, R_REF):
            if len(idx) >= N_REF:
                g.append(float(np.percentile(X[idx, 2], 30)))
        if not g:
            continue
        zr = max(g); lift = b - zr
        if lift > LIFT:
            out.append(dict(oid=oi, zbot=float(b), zref=zr, lift=float(lift), xy=[float(cx), float(cy)]))
    return out


def extend_down(o, xy, zbot, znew, R):
    """gold m_float_land.extend_down, unchanged"""
    lst = o.get('parts') or ([b for b in o.get('boxes') or [] if b.get('frame', -1) == -1] or (o.get('boxes') or [])[:1])
    if lst:
        best = None
        for i, p in enumerate(lst):
            if 'center' not in p or 'size' not in p or p.get('shape', 'box') not in ('box', 'cyl'):
                continue
            Rm = np.asarray(p.get('R', np.eye(3)), float)
            if abs(Rm[2, 2]) < 0.98:
                continue
            c = np.asarray(p['center'], float); sz = np.abs(np.asarray(p['size'], float))
            hz = 0.5 * float((np.abs(Rm) @ sz)[2]); b = c[2] - hz
            d = abs(b - zbot) + 0.2 * np.linalg.norm(c[:2] - xy)
            if best is None or d < best[0]:
                best = (d, i, b, c, sz, Rm)
        if best is None or best[0] > 0.6:
            return None
        _, i, b, c, sz, Rm = best
        gz = R.ground_z(np.array([c[:2]]))[0]
        if not np.isfinite(gz) or b - gz > GROUNDED:
            return None
        if b < gz - 0.3:
            return None
        znew = max(znew, gz - MAX_BURY)
        if znew >= b - 1e-3:
            return None
        top = c[2] + 0.5 * float((np.abs(Rm) @ sz)[2])
        ax = int(np.argmax(np.abs(Rm[2, :])))
        sz2 = sz.copy(); sz2[ax] = sz[ax] + (b - znew) / max(abs(Rm[2, ax]), 1e-6)
        lst[i]['size'] = [float(x) for x in sz2]
        lst[i]['center'] = [float(c[0]), float(c[1]), float(0.5 * (top + znew))]
        return f"part {i} bottom {b:.2f} -> {znew:.2f}"
    if o.get('poly') and float(o.get('height') or 0) > 0:
        P = np.asarray(json.loads(o['poly']) if isinstance(o['poly'], str) else o['poly'], float)
        b = float(P[:, 2].min()) - float(o.get('thickness') or 0)
        gz = R.ground_z(np.array([P[:, :2].mean(0)]))[0]
        if not np.isfinite(gz) or b - gz > GROUNDED:
            return None
        znew = max(znew, gz - MAX_BURY); dz = b - znew
        if dz <= 1e-3:
            return None
        o['thickness'] = float(o.get('thickness') or 0) + dz
        return f"prism thickness +{dz:.2f}"
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--out', required=True); a, _unk = ap.parse_known_args(); t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    s = json.load(open(a.inp)); log = dict(module='m_float_land_ds', ref='staging LiDAR ground (lidar_ground, P30 r=1 m)', fixed=[], skipped=[])
    sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'))
    import _w1_ground as W1
    X, _lab, _n = RB.lidar_ground(a.key)
    if len(X) < 10:
        log['status'] = 'no lidar ground'
    else:
        kd = cKDTree(X[:, :2])
        R = G.Raster(dict(s, objects=[o for o in s['objects'] if W1.is_ground(o)]))
        fl = floating_ds(s, X, kd); log['float_n'] = len(fl)
        for f in fl:
            o = s['objects'][f['oid']]
            note = extend_down(o, np.array(f['xy']), f['zbot'], f['zref'] + TARGET, R)
            (log['fixed'] if note else log['skipped']).append(dict(id=o.get('id'), cat=o.get('category'), lift=round(f['lift'], 2), note=note))
    log['secs'] = round(time.time() - t0, 1)
    json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_float_land_ds_log.json', 'w'), indent=1)
    print(json.dumps(dict(fixed=len(log['fixed']), skipped=len(log['skipped']), secs=log['secs'])))


if __name__ == '__main__':
    main()
