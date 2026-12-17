#!/usr/bin/env python
"""m_gr5_gfix (GR5; generic, no scene ids).  Residual D45 / D46 on REBUILT ground pieces (ids gr1_*) after m_ground_rebuild.
The rebuild pins its 1 m height field to the LiDAR ground (membrane), but piece vertices between raster nodes / beyond VFIX_MAX can stay
off it (D45), and a pinned spike inside a small piece makes a steep slab the LiDAR does not confirm (D46).  Vertex-level closure with the
detectors' OWN references (nothing loosened):
  D45: every vertex the D45 rule flags (m_ground_z._scan: its discs, tolerances, confirmation) -> its LiDAR z (no VFIX_MAX cap).
  D46: every rebuilt piece the D46 rule flags (m_slab_thin.steep_ground: > 35 deg over > 1 m, LiDAR not confirming) -> each vertex to the
       D46 LiDAR ground (w1 Lidar.ground_z); vertices with no LiDAR -> the median of the piece's LiDAR-set vertices; a piece still steep
       after FLAT_AFTER rounds that has a vertex without LiDAR (cannot ever be confirmed) is flattened to that median.
Vertices are keyed by xy: a shared vertex gets the same z in every piece (no cracks).  Iterated until neither rule fires (<= ITERS).
  python m_gr5_gfix.py --in REBUILT/scene.json --key KEY --out OUTDIR
"""
import argparse, json, os, sys
import numpy as np
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, MOD)
import m_ground_z as MZ
import m_slab_thin as ST
ITERS = 8; FLAT_AFTER = 2
mine = lambda o: str(o.get('id', '')).startswith('gr1_') and o.get('kind') == 'stuff' and o.get('poly') is not None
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
            if not have:                                 # no LiDAR at any vertex (far / under a deck): nothing can confirm the slope ->
                med = float(np.median(P[:, 2])); n46 += 1   # flattened to the median of its own vertices (removes a lone spike)
                for v in P:
                    fixz.setdefault(kxy(v[0], v[1]), med)
                log['flattened_nolidar'] = log.get('flattened_nolidar', 0) + 1
                continue
            med = float(np.median(have)); n46 += 1
            if len(have) == len(g) or it < FLAT_AFTER:
                for v, x in zip(P, g):
                    fixz.setdefault(kxy(v[0], v[1]), float(x) if x is not None else med)
            else:                                        # some vertex has no LiDAR: the slope can never be confirmed -> the piece is
                for v in P:                              # flattened to its measured median (a real step stays in its neighbours)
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
    main()
