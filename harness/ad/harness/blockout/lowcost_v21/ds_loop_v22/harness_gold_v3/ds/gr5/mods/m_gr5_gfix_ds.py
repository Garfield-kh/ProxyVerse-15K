

import argparse, json, os, sys
import numpy as np
MOD = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules')
sys.path.insert(0, MOD)
import m_ground_z as MZ
import m_slab_thin as ST
ITERS = 8; FLAT_AFTER = 2
mine = (lambda o: ST.W.is_ground_poly(o)) if os.environ.get('GR5_GFIX_ALL') == '1' else (lambda o: str(o.get('id', '')).startswith('gr1_') and o.get('kind') == 'stuff' and o.get('poly') is not None)
kxy = lambda x, y: (round(float(x), 4), round(float(y), 4))

def P_of(o):
    p = o['poly']
    return np.asarray(json.loads(p) if isinstance(p, str) else p, float)

def apply(S, fixz):
    n = 0
    for o in S['objects']:
        if not mine(o):
            continue
        P = P_of(o); ch = False
        for v in P:
            z = fixz.get(kxy(v[0], v[1]))
            if z is not None and abs(z - v[2]) > 1e-4:
                v[2] = z; ch = True
        if ch:
            o['poly'] = [[float(a), float(b), round(float(c), 4)] for a, b, c in P]; n += 1
    return n

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.inp)); lg = MZ.LG(a.key); L = ST.lidar(a.key); log = dict(iters=[])
    for it in range(ITERS):
        sub = dict(S, objects=[o for o in S['objects'] if mine(o)])
        fixz = {}
        n45 = 0
        for k, P, zl, d, bad in MZ._scan(sub, lg):
            for v, z in zip(P[bad], zl[bad]):
                fixz[kxy(v[0], v[1])] = float(z); n45 += 1
        n46 = 0
        for h in ST.steep_ground(sub, L):
            P = P_of(sub['objects'][h['i']]); g = [L.ground_z(v[:2]) for v in P]
            have = [x for x in g if x is not None]
            if not have:
                med = float(np.median(P[:, 2])); n46 += 1
                for v in P:
                    fixz.setdefault(kxy(v[0], v[1]), med)
                log['flattened_nolidar'] = log.get('flattened_nolidar', 0) + 1
                continue
            med = float(np.median(have)); n46 += 1
            if len(have) == len(g) or it < FLAT_AFTER:
                for v, x in zip(P, g):
                    fixz.setdefault(kxy(v[0], v[1]), float(x) if x is not None else med)
            else:
                for v in P:
                    fixz.setdefault(kxy(v[0], v[1]), med)
                log['flattened'] = log.get('flattened', 0) + 1
        if not fixz:
            log['iters'].append(dict(d45_vertices=0, d46_pieces=0)); break
        nchg = apply(S, fixz)
        log['iters'].append(dict(d45_vertices=n45, d46_pieces=n46, pieces_changed=nchg))
        if nchg == 0:
            break
    json.dump(S, open(f'{a.out}/scene.json', 'w'))
    json.dump(log, open(f'{a.out}/m_gr5_gfix_log.json', 'w'), indent=1)
    print(json.dumps(log))

if __name__ == '__main__':
    import sys as _ds_boundary_sys
    _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
    main()
