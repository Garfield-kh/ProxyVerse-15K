

import argparse, json, os, sys
import numpy as np
MOD = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules')
F16 = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
sys.path.insert(0, MOD); sys.path.insert(0, F16)
import _w1_ground as W
import f16_ground as FG
G = FG.G
STAND = 0.35; MIN_DZ = 0.02; ATTACH = 1.0; MAX_DZ = 6.0; TRACK_FLOAT = 0.15; WIDE = 1.0; LAND_GAP = 0.05
CROWNED = {'tree', 'palm tree', 'palm', 'vegetation'}
VEG = {'tree', 'palm tree', 'palm', 'shrub', 'bush', 'hedge', 'vegetation', 'plant'}

def ground(S):
    return G.Raster(dict(S, objects=[o for o in S['objects'] if W.is_ground(o)]), res=0.25)

def trunk_only(o, dz):

    ps = [p for p in o.get('parts') or [] if 'center' in p and 'size' in p]
    if not ps:
        return False
    lo = min(ps, key=lambda p: p['center'][2] - abs(p['size'][2]) / 2)
    if not (str(lo.get('shape', '')) in ('cyl', 'cylinder') or lo.get('role') == 'trunk'):
        return False
    h = abs(float(lo['size'][2])); bot = lo['center'][2] - h / 2; top = bot + h
    nb = bot + dz
    if top - nb < 0.2:
        return False
    sz = list(lo['size']); sz[2] = top - nb; lo['size'] = sz
    lo['center'] = [lo['center'][0], lo['center'][1], (top + nb) / 2]
    return True

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--ref', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args()
    S = json.load(open(a.inp)); ref = json.load(open(a.ref)); os.makedirs(a.out, exist_ok=True)
    Rn, Ro = ground(S), ground(ref)
    cand = []
    log = dict(carried=0, mounted=0, skipped_big=0, dz_max=0.0, track_boxes=0, trunk_adjusted=0)
    for k, o in enumerate(S['objects']):
        if FG.track(o) and not G.is_flat_poly(o):
            bs = [b for b in o.get('boxes') or [] if 'center' in b]
            if bs:
                C = np.array([b['center'][:2] for b in bs], float); go, gn = Ro.ground_z(C), Rn.ground_z(C)
                for b, a0, a1 in zip(bs, go, gn):
                    if not (np.isfinite(a0) and np.isfinite(a1)) or abs(a1 - a0) > MAX_DZ:
                        continue
                    bot = b['center'][2] - abs(float(b['size'][2])) / 2 if 'size' in b else None
                    gap = (bot - a0) if bot is not None else 0.0
                    dz = float(a1 - a0) - max(0.0, gap - TRACK_FLOAT)
                    if abs(dz) > 0.005:
                        b['center'] = [b['center'][0], b['center'][1], b['center'][2] + dz]; log['track_boxes'] += 1
            continue
        if G.is_flat_poly(o) or FG.is_bld(o) or str(o.get('kind', '')).lower() in ('stuff', 'human'):
            continue
        ps = FG._static_prims(o)
        if not ps:
            continue
        V = np.vstack([G.prim_vertices(p) for p in ps]); zb = float(V[:, 2].min())
        cand.append((k, V, zb))
    moved = []
    rest = []
    for k, V, zb in cand:
        low = V[V[:, 2] <= zb + 0.3][:, :2]
        go, gn = Ro.ground_z(low), Rn.ground_z(low)
        ok = np.isfinite(go) & np.isfinite(gn)
        if not ok.any() or zb - float(np.nanmax(go[ok])) > STAND:
            rest.append((k, V, zb)); continue
        wide = np.ptp(low[ok], axis=0).max() > WIDE if ok.sum() > 1 else False
        cont = (lambda g: float(np.max(g))) if wide else (lambda g: float(np.median(g)))
        c_old, c_new = cont(go[ok]), cont(gn[ok])
        gap = zb - c_old
        gap_new = min(gap, LAND_GAP) if gap > 0 else gap
        dz = c_new + gap_new - zb
        if abs(dz) > MAX_DZ:
            log['skipped_big'] += 1; continue
        o = S['objects'][k]
        if abs(dz) > MIN_DZ:
            if str(o.get('category', '')).lower() in VEG and trunk_only(o, dz):
                log['trunk_adjusted'] += 1
            elif str(o.get('category', '')).lower() in VEG and dz > 0:
                log['veg_not_raised'] = log.get('veg_not_raised', 0) + 1

            elif str(o.get('category', '')).lower() in CROWNED:
                log['crown_kept'] = log.get('crown_kept', 0) + 1

            else:
                FG.shift_static(o, -dz); log['carried'] += 1
            log['dz_max'] = max(log['dz_max'], round(abs(dz), 3))
        moved.append((V[:, :2], dz if str(o.get('category', '')).lower() not in VEG else 0.0))
    for k, V, zb in rest:
        best = None
        c = V[:, :2]
        for xy, dz in moved:
            d = float(np.min(np.linalg.norm(c[:, None, :] - xy[None, :, :], axis=2)))
            if d <= ATTACH and (best is None or d < best[0]):
                best = (d, dz)
        if best is not None and abs(best[1]) > MIN_DZ:
            FG.shift_static(S['objects'][k], -best[1]); log['mounted'] += 1
    json.dump(S, open(f'{a.out}/scene.json', 'w'))
    json.dump(log, open(f'{a.out}/m_ground_carry_log.json', 'w'), indent=1)
    print(json.dumps(log))

if __name__ == '__main__':
    import sys as _ds_boundary_sys
    _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
    main()
