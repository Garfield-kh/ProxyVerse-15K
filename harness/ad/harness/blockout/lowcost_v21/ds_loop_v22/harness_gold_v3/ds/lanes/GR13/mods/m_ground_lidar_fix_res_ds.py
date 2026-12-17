

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _gr13_sys
for _p in ((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g13/mods'), (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'), (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/GR13/mods')):
    if _p not in _gr13_sys.path:
        _gr13_sys.path.insert(1, _p)

import argparse, json, os, sys, time
import numpy as np
M = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, M)
import m_ground_z as MZ
import m_slab_thin as MS
ITERS = 12; SL = 0.55

EXTRA = set()

def mine(o):
    i = str(o.get('id', ''))
    return (o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and (i.startswith('gr1_') or i.startswith('gr3_') or ('~t' in i and i.endswith('_0')))) or (i in EXTRA and bool(o.get('poly')))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--extra'); a, _unk = ap.parse_known_args(); t0 = time.time()
    if a.extra:
        EXTRA.update(json.load(open(a.extra)))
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
    nb = {}
    for i in idx:
        ks = [key(v[0], v[1]) for v in s['objects'][i]['poly']]
        for a_, b_ in zip(ks, ks[1:] + ks[:1]):
            if a_ != b_:
                nb.setdefault(a_, set()).add(b_); nb.setdefault(b_, set()).add(a_)
    free = set(); pinned = set(); band = {}
    clipb = lambda k, z: min(max(z, band[k][0]), band[k][1]) if k in band else z
    for it in range(ITERS):
        Z = np.array([zof(k) for k in keys])
        zl, tol = lg.z(XY, Z)
        bad = np.isfinite(zl) & (np.abs(Z - zl) > 0.9 * tol)
        for n in np.flatnonzero(bad):
            setz(keys[n], zl[n]); band[keys[n]] = (zl[n] - 0.85 * tol[n], zl[n] + 0.85 * tol[n])
        sub = dict(s, objects=[s['objects'][i] for i in idx])
        hits = MS.steep_ground(sub, L)
        for h in hits:
            o = sub['objects'][h['i']]
            for v in o['poly']:
                k = key(v[0], v[1]); z = lz(k)
                if z is not None:
                    setz(k, z); pinned.add(k); free.discard(k)
                elif k not in pinned:
                    free.add(k)
        for sweep in range(40):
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
        for h in h2:
            o = sub['objects'][h['i']]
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
