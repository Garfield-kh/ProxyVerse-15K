#!/usr/bin/env python
"""m_ground_lidar_fix (GR3; generic, no scene ids).  Classes D45 / D46 residue on the rebuilt ground pieces.
The rebuild pins its 1 m height field to the LiDAR ground, but piece vertices fall between raster nodes / on the far apron, and the old
per-vertex fix was capped (VFIX_MAX), so a few vertices stay > tol off the LiDAR (D45) or a piece ends up a steep plate whose corners the
LiDAR does not confirm (D46).

Fix at vertex-graph level (a vertex shared by several pieces has one z -> moved in every piece at once: no cracks), iterated:
  D45  every rebuilt vertex the D45 rule flags (m_ground_z.LG: same discs / tolerances / confirmation) is pinned to its LiDAR reference
       (no magnitude cap).
  D46  every rebuilt piece the D46 rule flags (m_slab_thin.steep_ground: > 35 deg, rise > 1 m, not LiDAR-confirmed): its corners that
       have LiDAR ground (2 m disc, the rule's own) are pinned to it; its corners without LiDAR become free and are slope-limited
       against their graph neighbours (edge slope <= SL) -> the plate is either confirmed by the LiDAR or no longer steep.
Rebuilt pieces = ids gr1_* / gr3_* and clipped tiles ~t*_0.  Old ground is not touched.
  python m_ground_lidar_fix.py --in scene.json --key KEY --out OUTDIR
"""
import os
# G14-gr13: DS port of gold GR3 m_ground_lidar_fix_next.py; _adref dense ground pins -> ds_dense_ground (staging LiDAR robust fit)
# ---- G14-gr13 DS header: generator boundary (audit hook, empty PATCH_DIR, gold zone raster off) + DS helper paths
if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _gr13_sys
for _p in ((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g13/mods'), (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'), (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/GR13camv4/mods')):
    if _p not in _gr13_sys.path:
        _gr13_sys.path.insert(1, _p)

import argparse, json, os, sys, time
import numpy as np
M = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, M)
import m_ground_z as MZ
import m_slab_thin as MS
ITERS = 12; SL = 0.55; FOOT_R = 2.0; AD_R = 0.7; AD_N = 5; AD_DZ = 0.4
DG_CELL = 0.5; DG_PCT = 20; DG_TOL = 0.15; DG_MIN = 2


def ds_dense_ground(key):
    """G14-gr13 replacement of v2far/_adref/<key>/ground.npz (evaluator dense ground, not a DS input): robust LiDAR ground fit from
    staging points_static_sem.npz.  Ground-class returns (road / sidewalk / terrain ... = m_ground_rebuild_ds.LG_CLS, ghost-filtered:
    lidar_ground) -> per DG_CELL cell low percentile DG_PCT (cells with >= DG_MIN returns) -> 3x3 median smoothing of the cell surface
    (NaN-aware) -> returns farther than DG_TOL from the smoothed surface are rejected as outliers.  Returns the kept returns (N, 3)."""
    import m_ground_rebuild_ds as _RB
    X, _lab, _n = _RB.lidar_ground(key)
    if len(X) < 50:
        return None
    ij = np.floor(X[:, :2] / DG_CELL).astype(np.int64); i0 = ij.min(0); ij -= i0; nx, ny = ij.max(0) + 1
    lin = ij[:, 0] * ny + ij[:, 1]; order = np.argsort(lin, kind='stable'); ls = lin[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ls)) + 1]; ends = np.r_[starts[1:], len(ls)]
    Z = np.full(nx * ny, np.nan)
    for a_, b_ in zip(starts, ends):
        if b_ - a_ >= DG_MIN:
            Z[ls[a_]] = np.percentile(X[order[a_:b_], 2], DG_PCT)
    Z = Z.reshape(nx, ny); P = np.pad(Z, 1, constant_values=np.nan)
    st = np.stack([P[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); Zs = np.nanmedian(st, axis=0)
    zc = Zs[ij[:, 0], ij[:, 1]]
    keep = np.isfinite(zc) & (np.abs(X[:, 2] - zc) <= DG_TOL)
    return X[keep][:, :3]
STANDING = ('tree', 'palm', 'pole', 'lamp', 'light', 'post', 'column', 'pillar', 'sign', 'bollard', 'hydrant', 'trunk', 'mast')   # SL: edge slope limit of free vertices (~29 deg, under the D46 35 deg)


def mine(o):
    i = str(o.get('id', ''))
    return o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and (i.startswith('gr1_') or i.startswith('gr3_') or ('~t' in i and i.endswith('_0')))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--out', required=True); a, _unk = ap.parse_known_args(); t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    s = json.load(open(a.inp)); log = dict(module='m_ground_lidar_fix', iters=[])
    idx = [i for i, o in enumerate(s['objects']) if mine(o)]
    for i in idx:
        p = s['objects'][i]['poly']
        s['objects'][i]['poly'] = [list(map(float, v)) for v in (json.loads(p) if isinstance(p, str) else p)]
    key = lambda x, y: (round(x, 4), round(y, 4))
    occ = {}
    for i in idx:
        for j, v in enumerate(s['objects'][i]['poly']):
            occ.setdefault(key(v[0], v[1]), []).append((i, j))
    keys = list(occ)
    XY = np.array(keys, float)
    lg = MZ.LG(a.key); L = MS.lidar(a.key)

    def zof(k):
        i, j = occ[k][0]; return s['objects'][i]['poly'][j][2]

    def setz(k, z):
        for i, j in occ[k]:
            s['objects'][i]['poly'][j][2] = round(float(z), 4)
    lcache = {}

    def lz(k):
        if k not in lcache:
            lcache[k] = L.ground_z(np.array(k, float))
        return lcache[k]
    nb = {}                                                        # vertex graph (ring edges of the rebuilt pieces)
    for i in idx:
        ks = [key(v[0], v[1]) for v in s['objects'][i]['poly']]
        for a_, b_ in zip(ks, ks[1:] + ks[:1]):
            if a_ != b_:
                nb.setdefault(a_, set()).add(b_); nb.setdefault(b_, set()).add(a_)
    free = set(); pinned = set(); band = {}                      # band: D45-flagged vertex -> allowed z interval (its LiDAR +- 0.85 tol)
    clipb = lambda k, z: min(max(z, band[k][0]), band[k][1]) if k in band else z
    # D15 class (ground side): under the feet of standing structures (trunks, poles, posts) the rebuilt ground follows the evaluator's
    # dense LiDAR ground (_adref median, the D15 float reference) where it is > AD_DZ off it -- in sparse-LiDAR spots the D45 discs
    # allow up to 2 m, and an object landed on that ground floats against the dense reference.  Pinned + banded (kept by the loop).
    A = ds_dense_ground(a.key)                                    # G14-gr13: staging LiDAR robust ground (replaces _adref)
    if A is not None and len(A):
        from scipy.spatial import cKDTree
        kdA = cKDTree(A[:, :2])
        feet = []
        for o in s['objects']:
            c = str(o.get('category', '')).lower()
            if str(o.get('kind', '')).lower() != 'static' or not any(t in c for t in STANDING):
                continue
            L_ = o.get('parts') or [b for b in o.get('boxes') or [] if b.get('frame', -1) == -1]
            if L_:
                lo_ = min(L_, key=lambda p: p['center'][2] - abs(p['size'][2]) / 2)
                feet.append(lo_['center'][:2])
        if feet:
            kdF = cKDTree(np.array(feet, float)); d_, _ = kdF.query(XY, distance_upper_bound=FOOT_R)
            nad = 0
            for n in np.flatnonzero(np.isfinite(d_)):
                ii = kdA.query_ball_point(XY[n], AD_R)
                if len(ii) < AD_N:
                    continue
                za = float(np.median(A[ii, 2])); k = keys[n]
                if abs(zof(k) - za) > AD_DZ:
                    zl1, tol1 = lg.z(XY[n:n + 1], np.array([za]))
                    if np.isfinite(zl1[0]) and abs(za - zl1[0]) > 0.85 * tol1[0]:
                        continue                                     # the D45 reference disagrees: leave it to the D45 rule
                    setz(k, za); pinned.add(k); band[k] = (za - 0.15, za + 0.15); nad += 1
            log['adref_feet_pinned'] = nad
    for it in range(ITERS):
        Z = np.array([zof(k) for k in keys])
        zl, tol = lg.z(XY, Z)
        bad = np.isfinite(zl) & (np.abs(Z - zl) > 0.9 * tol)
        for n in np.flatnonzero(bad):
            setz(keys[n], zl[n]); band[keys[n]] = (zl[n] - 0.85 * tol[n], zl[n] + 0.85 * tol[n])
        sub = dict(s, objects=[s['objects'][i] for i in idx])
        hits = MS.steep_ground(sub, L)
        for h in hits:                                             # steep plate: LiDAR-measured corners pinned to the LiDAR,
            o = sub['objects'][h['i']]                             # the others become free (slope-limited against their neighbours)
            for v in o['poly']:
                k = key(v[0], v[1]); z = lz(k)
                if z is not None:
                    setz(k, z); pinned.add(k); free.discard(k)
                elif k not in pinned:
                    free.add(k)
        for sweep in range(40):                                    # graph slope limiter on the free vertices (edge slope <= SL)
            mv = 0.0
            for k in free:
                ns = nb.get(k)
                if not ns:
                    continue
                z0 = zof(k); lo, hi = -1e9, 1e9
                for n_ in ns:
                    d = max(1e-3, ((k[0] - n_[0]) ** 2 + (k[1] - n_[1]) ** 2) ** 0.5); zn = zof(n_)
                    lo = max(lo, zn - SL * d); hi = min(hi, zn + SL * d)
                z1 = clipb(k, 0.5 * (lo + hi) if lo > hi else min(max(z0, lo), hi))
                if abs(z1 - z0) > 1e-4:
                    setz(k, z1); mv = max(mv, abs(z1 - z0))
            if mv < 1e-3:
                break
        sub = dict(s, objects=[s['objects'][i] for i in idx])
        h2 = MS.steep_ground(sub, L)
        for h in h2:                                               # still steep (sliver / boxed in): unmeasured corners -> mean of
            o = sub['objects'][h['i']]                             # the measured ones (or of its own corners), then locked
            ks = [key(v[0], v[1]) for v in o['poly']]; ls = [lz(k) for k in ks]
            conf = [z for z in ls if z is not None]
            fill = float(np.mean(conf)) if conf else float(np.mean([zof(k) for k in ks]))
            for k, z in zip(ks, ls):
                if z is None:
                    setz(k, clipb(k, fill)); free.discard(k); pinned.add(k)
        log['iters'].append(dict(d45_pinned=int(bad.sum()), d46_pieces=len(hits), d46_after_limiter=len(h2), free=len(free), pinned=len(pinned)))
        if not bad.any() and not hits:
            break
    sub = dict(s, objects=[s['objects'][i] for i in idx])
    log['final_d45'] = len(MZ.detect(json.loads(json.dumps(sub)), dict(key=a.key))); log['final_d46'] = len(MS.steep_ground(sub, L))
    log['secs'] = round(time.time() - t0, 1)
    json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_ground_lidar_fix_log.json', 'w'), indent=1)
    print(json.dumps(log))


if __name__ == '__main__':
    main()
