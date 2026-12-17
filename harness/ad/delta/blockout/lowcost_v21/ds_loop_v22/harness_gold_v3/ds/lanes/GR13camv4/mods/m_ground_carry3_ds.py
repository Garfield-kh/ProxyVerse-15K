#!/usr/bin/env python
"""m_ground_carry (GR1; generic, no scene ids): after the ground was rebuilt (m_ground_rebuild), carry the static entities that stood
on the OLD ground by the local ground change, so they stand on the new ground exactly as before (same contact, same gap).
  standing  = static, non-building, non-track entity whose bottom was at most STAND m above (or anywhere below) the old ground top under its
              lowest part -> put on the new ground with the same contact (highest ground under a wide foot, ground at a thin foot); old
              hovering is landed to <= LAND_GAP, old sinking depth is kept.  Vegetation: only the trunk foot moves (crown stays on the LiDAR).
  mounted   = static entities NOT standing (lamp heads, signs, arms on a pole) whose footprint lies within ATTACH m of a carried entity
              -> translated by the same dz as the nearest carried entity, so fixtures stay on their poles.
Buildings / walls are never moved.  GT tracks: every box is shifted by the ground change under it (same height above ground as before; hovering capped at TRACK_FLOAT).
  python m_ground_carry.py --in NEW/scene.json --ref OLD/scene.json --out OUTDIR
"""
import os
# G14-gr13: DS port of gold GR3 m_ground_carry.py (logic unchanged; --ref = the DS lane input, never a gold scene)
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

import argparse, json, os, sys
import numpy as np
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
F16 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
sys.path.insert(0, MOD); sys.path.insert(0, F16)
import _w1_ground as W
import f16_ground as FG
G = FG.G
STAND = 0.35; MIN_DZ = 0.02; ATTACH = 1.0; MAX_DZ = 6.0; TRACK_FLOAT = 0.15; WIDE = 1.0; LAND_GAP = 0.005; TOUCH = 0.05; SPREAD = 0.5; BURY_MAX = 1.5
VEG = {'tree', 'palm tree', 'palm', 'shrub', 'bush', 'hedge', 'vegetation', 'plant'}


def ground(S):
    return G.Raster(dict(S, objects=[o for o in S['objects'] if W.is_ground(o)]), res=0.25)


def trunk_only(o, dz):
    """vegetation: move only the bottom of the lowest part (trunk) by dz, keep its top -> the crown does not move.  False if no such part."""
    ps = [p for p in o.get('parts') or [] if 'center' in p and 'size' in p]
    if not ps:                                     # GR3: templated single-box tree -> its box bottom moves, its top (crown) stays (D38)
        ps = [b for b in o.get('boxes') or [] if b.get('frame', -1) == -1 and 'center' in b and 'size' in b][:1]
    if not ps:
        return False
    lo = min(ps, key=lambda p: p['center'][2] - abs(p['size'][2]) / 2)
    if str(lo.get('shape', 'box')) not in ('box', 'cyl'):        # GR3: a shrub's only part is its crown ellipsoid -> moved whole, never
        return False                                             # stretched (a stretched ball grows past 3 m -> D12 grey blob)
    h = abs(float(lo['size'][2])); bot = lo['center'][2] - h / 2; top = bot + h
    nb = bot + dz
    if top - nb < 0.2:
        return False
    sz = list(lo['size']); sz[2] = top - nb; lo['size'] = sz
    lo['center'] = [lo['center'][0], lo['center'][1], (top + nb) / 2]
    return True


def carry(S, ref):
    """G14-gr13: in place on S (new ground) given ref (old ground scene = the DS lane input) -> log"""
    Rn, Ro = ground(S), ground(ref)
    cand = []; fixed = []
    log = dict(carried=0, mounted=0, skipped_big=0, dz_max=0.0, track_boxes=0, trunk_adjusted=0)
    for k, o in enumerate(S['objects']):
        if FG.track(o) and not G.is_flat_poly(o):            # GT tracks: every box keeps its height above the local ground
            bs = [b for b in o.get('boxes') or [] if 'center' in b]
            if bs:
                C = np.array([b['center'][:2] for b in bs], float); go, gn = Ro.ground_z(C), Rn.ground_z(C)
                for b, a0, a1 in zip(bs, go, gn):
                    if not (np.isfinite(a0) and np.isfinite(a1)) or abs(a1 - a0) > MAX_DZ:
                        continue
                    bot = b['center'][2] - abs(float(b['size'][2])) / 2 if 'size' in b else None
                    gap = (bot - a0) if bot is not None else 0.0
                    dz = float(a1 - a0) - max(0.0, gap - TRACK_FLOAT)      # same height above ground; hovering capped at TRACK_FLOAT
                    if abs(dz) > 0.005:
                        b['center'] = [b['center'][0], b['center'][1], b['center'][2] + dz]; log['track_boxes'] += 1
            continue
        if G.is_flat_poly(o) or FG.is_bld(o) or str(o.get('kind', '')).lower() in ('stuff', 'human'):
            if not G.is_flat_poly(o) and str(o.get('kind', '')).lower() != 'human':   # fixed solids never carried (buildings, walls,
                try:                                                                   # stuff tanks / decks / roofs): per-primitive boxes
                    for p in G.prims_of(o, static_only=False):
                        Vf = G.prim_vertices(p); fixed.append((Vf.min(0) - TOUCH, Vf.max(0) + TOUCH))
                except Exception:
                    pass
            continue
        ps = FG._static_prims(o)
        if not ps:
            continue
        V = np.vstack([G.prim_vertices(p) for p in ps]); zb = float(V[:, 2].min())
        cand.append((k, V, zb))
    moved = []        # (xy array, dz)
    rest = []
    plan = {}         # k -> (dz, veg)
    for k, V, zb in cand:
        low = V[V[:, 2] <= zb + 0.3][:, :2]
        go, gn = Ro.ground_z(low), Rn.ground_z(low)
        ok = np.isfinite(go) & np.isfinite(gn)
        if not ok.any() or zb - float(np.nanmax(go[ok])) > STAND:      # standing on or sunk into the old ground
            rest.append((k, V, zb)); continue
        wide = np.ptp(low[ok], axis=0).max() > WIDE if ok.sum() > 1 else False
        cont = (lambda g: float(np.max(g))) if wide else (lambda g: float(np.median(g)))   # wide foot: no penetration (highest ground);
        c_old, c_new = cont(go[ok]), cont(gn[ok])                                         # thin pole: the ground at the foot
        gap = zb - c_old
        gap_new = min(gap, LAND_GAP) if gap > 0 else gap             # slight hovering is landed (<= LAND_GAP); sunk depth is kept
        dz = c_new + gap_new - zb
        if abs(dz) > MAX_DZ:
            log['skipped_big'] += 1; continue
        gc = Rn.ground_z(low[ok].mean(0)[None])[0]                    # GR3: never pushed > BURY_MAX under the top ground at its own
        if np.isfinite(gc) and zb + dz < gc - BURY_MAX:                # centre (a foot ring straddling a step / pit; D62 below ground)
            dz = gc - BURY_MAX - zb; log['bury_capped'] = log.get('bury_capped', 0) + 1
        plan[k] = (dz, str(S['objects'][k].get('category', '')).lower() in VEG)
    # GR3: a non-standing entity resting on / hung from a fixed solid (roof on walls, sign on a facade) stays where it is
    FL = np.array([a for a, b in fixed]) if fixed else np.zeros((0, 3)); FH = np.array([b for a, b in fixed]) if fixed else np.zeros((0, 3))
    rest_keep = []; anch = set()
    for k, V, zb in rest:
        if len(FL) and np.any(np.all((V.min(0) <= FH) & (V.max(0) >= FL), axis=1)):
            plan[k] = (0.0, False); anch.add(k); log['anchored'] = log.get('anchored', 0) + 1
        else:
            rest_keep.append((k, V, zb))
    rest = rest_keep
    # GR3: fixture clusters.  Non-standing entities (heads, arms, panels) that touch each other and a standing entity form one
    # cluster and move by the standing members' dz (median), so a head hung on another head stays on it (D15 / D52 / D31 need the
    # parts connected).  Standing entities keep their own contact dz; vegetation is not clustered.
    box = {k: (V.min(0) - TOUCH, V.max(0) + TOUCH) for k, V, zb in cand}
    nonveg = [k for k, V, zb in cand if k in box and not (k in plan and plan[k][1]) and k not in anch]
    par = {k: k for k in nonveg}
    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    lo = np.array([box[k][0] for k in nonveg]) if nonveg else np.zeros((0, 3)); hi = np.array([box[k][1] for k in nonveg]) if nonveg else np.zeros((0, 3))
    for ii, k in enumerate(nonveg):
        ov = np.all((lo[ii] <= hi) & (hi[ii] >= lo), axis=1); ov[:ii + 1] = False
        for jj in np.flatnonzero(ov):
            if k in plan and nonveg[jj] in plan and abs(plan[k][0] - plan[nonveg[jj]][0]) > SPREAD:
                continue                                             # two standing entities on very different ground changes keep their
                                                                     # own contact (a shared dz lifted poles off their feet -> D31)
            ra, rb = f(k), f(nonveg[jj])
            if ra != rb:
                par[ra] = rb
    groups = {}
    for k in nonveg:
        groups.setdefault(f(k), []).append(k)
    cl_dz = {}; stretch_set = set()
    for mem in groups.values():
        st = [plan[k][0] for k in mem if k in plan]
        if len(mem) > 1 and st:
            if max(st) - min(st) <= SPREAD:                          # one rigid body on several feet (tank on legs, sign on two posts):
                d = min(st)                                          # all feet + fixtures by the same dz (the lowest: no foot hovers,
                                                                     # the others sink <= SPREAD)
                for k in mem:
                    cl_dz[k] = d
            else:                                                    # feet on very different ground changes holding one fixture
                for k in mem:                                        # (posts under a walkway roof): the fixture stays, every foot is
                    if k not in plan:                                # stretched to its own new ground, tops stay on the fixture
                        cl_dz[k] = 0.0
                    else:
                        stretch_set.add(k)
    log['clusters'] = sum(1 for m in groups.values() if len(m) > 1 and any(k in plan for k in m))
    rest2 = []
    for k, V, zb in rest:
        if k in cl_dz:                                               # rests on a rigid cluster: moves with it
            if abs(cl_dz[k]) > MIN_DZ:
                FG.shift_static(S['objects'][k], -cl_dz[k]); log['mounted'] += 1
            moved.append((V[:, :2], cl_dz[k]))
        else:
            rest2.append((k, V, zb))
    rest = rest2
    for k, V, zb in cand:
        if k not in plan:
            continue
        dz, veg = plan[k]; dz = cl_dz.get(k, dz)
        o = S['objects'][k]
        # GR3: an entity holding up a fixed solid (legs under a tank / deck, posts under a stuff roof) keeps its top on it: its foot
        # is stretched to the new ground instead of the whole entity being translated (the joint would open -> D16 / D15)
        V = [c for c in cand if c[0] == k][0][1]
        top_fixed = bool(abs(dz) > 0 and plan[k][0] != 0.0 and len(FL)) and bool(np.any(np.all((V.max(0) + TOUCH >= FL) & (V.min(0) - TOUCH <= FH), axis=1)
                        & (V.max(0)[2] <= FH[:, 2]) & (V.max(0)[2] >= FL[:, 2])))
        if abs(dz) > MIN_DZ:
            stretched = (veg or top_fixed or k in stretch_set) and trunk_only(o, dz)
            if stretched:
                log['trunk_adjusted'] += 1                            # crown / supported top stays; only the foot moves
            else:
                FG.shift_static(o, -dz); log['carried'] += 1
            log['dz_max'] = max(log['dz_max'], round(abs(dz), 3))
        else:
            stretched = veg
        moved.append((V[:, :2], 0.0 if (veg or stretched) else dz))
    # mounted fixtures, transitively (GR3: a signal head hung on another head / arm that is itself mounted moves with it; a
    # single pass left the outer head behind -> D15 float)
    todo = list(rest); log['mount_passes'] = 0
    while todo:
        nxt = []; added = []
        for k, V, zb in todo:
            best = None
            c = V[:, :2]
            for xy, dz in moved:
                d = float(np.min(np.linalg.norm(c[:, None, :] - xy[None, :, :], axis=2)))
                if d <= ATTACH and (best is None or d < best[0]):
                    best = (d, dz)
            if best is None:
                nxt.append((k, V, zb)); continue
            if abs(best[1]) > MIN_DZ:
                FG.shift_static(S['objects'][k], -best[1]); log['mounted'] += 1
            added.append((c, best[1]))
        log['mount_passes'] += 1
        if not added:
            break
        moved += added; todo = nxt
    return log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--ref', required=True)
    ap.add_argument('--out', required=True); a, _unk = ap.parse_known_args()
    S = json.load(open(a.inp)); ref = json.load(open(a.ref)); os.makedirs(a.out, exist_ok=True)
    log = carry(S, ref)
    json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_ground_carry_log.json', 'w'), indent=1, default=str); print(json.dumps(log, default=str))


if __name__ == '__main__':
    main()
