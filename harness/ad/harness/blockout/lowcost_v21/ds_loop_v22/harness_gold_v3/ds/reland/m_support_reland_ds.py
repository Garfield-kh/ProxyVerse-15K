#!/usr/bin/env python
"""m_support_reland_ds.py (GATE-RELAND, DS chain step right after the ground lanes; generic, no scene ids, no gold scene input).
After a ground swap every static entity must stand on the FINAL ground through its support relation (the ground lanes carry/reland
before their later ground passes - lidar_fix / residue / fix3 / mark_drape - so entities can be left off the final surface).
  groups  = gold f16_ground.clusters over NON-vegetation entities (primitives touching within 5 cm, or stacked rails) = rigid support groups
            (vegetation: one entity per group, trunk-only; foot ground = max ground under the group's lowest primitive):
            pole + lamp heads + arms + signals + signs on it move as one; furniture / solids / parked cars as one;
            + mounted fixtures (f16 'mounted' categories) that do not touch but hang within ATTACH m (xy) of a moved group's bbox -> same dz.
  sunk    : non-vegetation group bottom below the final ground top (max over its lowest primitive) by SUNK_MIN..BURY_MAX -> raised
            onto it (2 cm embed kept).  Vegetation and GT annotation boxes are never raised (LiDAR-placed / measured).
            LiDAR guard: bottom at or above the LiDAR ground there (1.5 m median of the AD LiDAR ground returns _adref ground.npz =
            sensor data, else f16 LidarGround) -> the slab is the suspect -> logged, not moved.
  hanging : heads / arms / signs with a mounting gap follow their NEAREST host group within ATTACH m, only if that host moved.
  floating: gold f16_ground.land_all, imported unchanged (clusters landed down <= 1.5 m, mounted fixtures exempt, LiDAR guard, penetration check).
Buildings / walls / ground / curbs / tracks are never moved.
  restore : (--ref = scene before the ground lane) pole-class entities the ground lane carried vertically go back to their measured height and
            only the shaft foot is stretched to the new ground (fixtures that were not carried stay attached; D31/D52/D64 class).
CLI: python m_support_reland_ds.py --in IN/scene.json --key KEY --out OUTDIR [--ref PRE_GROUND/scene.json]  -> OUTDIR/scene.json, OUTDIR/m_support_reland_log.json"""
import argparse, json, os, re, sys
import numpy as np
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
F16 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
GR13M = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/GR13/mods')
sys.path.insert(0, MOD); sys.path.insert(0, F16); sys.path.insert(0, GR13M)
import _w1_ground as W
import f16_ground as FG
import m_ground_carry3_ds as GC      # gold GR3 carry (DS copy): trunk_only, VEG
G = FG.G
SUNK_MIN, BURY_MAX, ATTACH, LG_TOL, EMBED = 0.15, 1.5, 1.0, 0.15, 0.02
GTID = re.compile(r'^(nuscenes|waymo|argo|kitti)[:_][0-9a-f]{8,}', re.I)
NOMOVE = re.compile(r'curb|kerb|plinth|island|median|step|stair|ramp|bridge|overpass|pillar|tunnel|platform|road|sidewalk|terrain|ground|marking|crosswalk', re.I)


POLE_RE = re.compile(r'pole|lamp|light|signal|post|mast|sign', re.I)


def pole_restore(S, REF, R, log):
    """--ref = the scene before the ground lane.  A pole-class entity the ground lane only translated vertically (carry) is put back at its
    measured height and only its shaft foot (lowest upright primitive) is stretched / shortened to the new ground: shaft on the ground,
    arms / heads / signs stay where the sensors put them, so fixtures that were not carried stay attached."""
    ref = {str(o.get('id')): o for o in REF['objects']}; n = 0
    Rref = G.Raster(dict(REF, objects=[o for o in REF['objects'] if W.is_ground(o)]), res=0.25)
    for o in S['objects']:
        if GTID.match(str(o.get('id', ''))) or FG.is_bld(o) or W.is_ground(o) or str(o.get('category', '')).lower() in GC.VEG \
                or str(o.get('kind', '')).lower() in ('stuff', 'dynamic', 'human'):
            continue
        polecls = bool(POLE_RE.search(str(o.get('category', ''))))
        r = ref.get(str(o.get('id'))); fld = 'parts' if o.get('parts') else 'boxes'      # box-only entities (pole_add_*) too
        ps = [p for p in o.get(fld) or [] if 'center' in p and 'size' in p]
        rp = [p for p in (r or {}).get(fld) or [] if 'center' in p and 'size' in p]
        if not r or len(ps) != len(rp) or not ps:
            continue
        d = np.array([np.asarray(p['center'], float) - np.asarray(q['center'], float) for p, q in zip(ps, rp)])
        if np.abs(d[:, :2]).max() > 0.01 or np.ptp(d[:, 2]) > 0.01 or abs(d[0, 2]) < 0.03 or \
                any(np.abs(np.asarray(p['size'], float) - np.asarray(q['size'], float)).max() > 0.01 for p, q in zip(ps, rp)):
            continue
        lo = min(range(len(rp)), key=lambda i: rp[i]['center'][2] - abs(rp[i]['size'][2]) / 2)
        q = rp[lo]; Rm = np.asarray(q.get('R', np.eye(3)), float)
        if not polecls or abs(Rm[2, 2]) < 0.99 or abs(q['size'][2]) < 1.5:
            # no upright shaft: a hanging fixture (arm / head / sign) whose bottom was > HANG_R above the old ground is put back at its
            # measured height (undo the carry); anything standing keeps the carried pose
            zb = q['center'][2] - abs(q['size'][2]) / 2; g0 = Rref.ground_z(np.array([q['center'][:2]]))[0]
            if np.isfinite(g0) and zb - g0 > 0.5:
                for p, qq in zip(ps, rp):
                    p['center'] = list(qq['center'])
                n += 1; log['ents'].append(dict(ids=[o['id']], action='pole_restore_fixture', undo_dz=round(float(d[0, 2]), 3)))
            continue
        cx, cy = q['center'][:2]; hx, hy = abs(q['size'][0]) / 2, abs(q['size'][1]) / 2
        g = R.ground_z(np.array([[cx, cy], [cx - hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy], [cx + hx, cy - hy]]))
        if not np.isfinite(g).any():
            continue
        g = float(np.nanmax(g)); top = q['center'][2] + abs(q['size'][2]) / 2; nb = g - EMBED
        if top - nb < 1.0:
            continue
        for p, qq in zip(ps, rp):
            p['center'] = list(qq['center'])
        p = ps[lo]; p['center'] = [p['center'][0], p['center'][1], (top + nb) / 2]; sz = list(p['size']); sz[2] = top - nb; p['size'] = sz
        n += 1; log['ents'].append(dict(ids=[o['id']], action='pole_restore_stretch', undo_dz=round(float(d[0, 2]), 3), foot_dz=round(nb - (q['center'][2] - abs(q['size'][2]) / 2), 3)))
    log['pole_restore'] = n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True); ap.add_argument('--out', required=True); ap.add_argument('--ref', default='')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.inp)); log = dict(raised=0, raised_veg_trunk=0, mounted_followed=0, sunk_lidar_suspect=0, sunk_too_deep=0, ents=[])
    R = G.Raster(dict(S, objects=[o for o in S['objects'] if W.is_ground(o)]), res=0.25)
    if a.ref and os.path.exists(a.ref):
        pole_restore(S, json.load(open(a.ref)), R, log)
    try:
        lgd = FG.LidarGround(a.key)
    except Exception:
        lgd = None
    from scipy.spatial import cKDTree
    gp = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_adref/%s/ground.npz') % a.key
    LG = np.load(gp)['G'][:, :3] if os.path.exists(gp) else np.zeros((0, 3)); LK = cKDTree(LG[:, :2]) if len(LG) else None
    def lidar_z(xy):
        if LK is None: return None
        ii = LK.query_ball_point(xy, 1.5)
        return float(np.median(LG[ii, 2])) if len(ii) >= 3 else None
    if a.ref and os.path.exists(a.ref):      # trees whose trunk foot the ground lane moved off the LiDAR ground: trunk back to the measured foot
        refo = {str(o.get('id')): o for o in json.load(open(a.ref))['objects']}; nv = 0
        for o in S['objects']:
            if str(o.get('category', '')).lower() not in GC.VEG: continue
            r = refo.get(str(o.get('id'))); ps = o.get('parts') or []; rp = (r or {}).get('parts') or []
            if not r or len(ps) != len(rp) or not ps: continue
            ch = [i for i, (p, q) in enumerate(zip(ps, rp)) if p.get('center') != q.get('center') or p.get('size') != q.get('size')]
            if len(ch) != 1 or not (str(ps[ch[0]].get('shape', '')) in ('cyl', 'cylinder') or ps[ch[0]].get('role') == 'trunk'): continue
            q, p = rp[ch[0]], ps[ch[0]]; zr = q['center'][2] - abs(q['size'][2]) / 2; zn = p['center'][2] - abs(p['size'][2]) / 2
            lg = lidar_z(np.asarray(q['center'][:2], float))
            if lg is not None and abs(zr - lg) <= 0.3 and abs(zn - lg) > 0.5:
                p['center'] = list(q['center']); p['size'] = list(q['size']); nv += 1
                log['ents'].append(dict(ids=[o['id']], action='veg_trunk_restore', foot_ref=round(zr, 2), foot_new=round(zn, 2), lidar=round(lg, 2)))
        log['veg_trunk_restore'] = nv
    items = []
    for o in S['objects']:
        if G.is_flat_poly(o) or FG.is_bld(o) or str(o.get('kind', '')).lower() in ('stuff', 'dynamic', 'human') or FG.track(o) or W.is_ground(o):
            continue
        if NOMOVE.search(str(o.get('category', ''))) or GTID.match(str(o.get('id', ''))):
            continue          # GT annotation boxes are measured: never moved by the ground (the ground is the suspect there)
        ps = FG._static_prims(o)
        if ps:
            items.append((o, ps))
    # vegetation never joins a rigid group (a crown touching a pole would drag the pole by the tree's ground): one entity each, trunk-only
    isveg = lambda o: str(o.get('category', '')).lower() in GC.VEG
    nv = [i for i, (o, _) in enumerate(items) if not isveg(o)]
    cl = [[nv[j] for j in c] for c in FG.clusters([items[i] for i in nv])] if nv else []
    # vegetation is not raised here (its trunk foot came from the LiDAR via the tree lanes / ground carry; gold carry keeps sinking depth)
    moved_bb = []; hosts = []
    in_moved = set()
    for c in cl:
        mem = [items[i] for i in c]
        prims = [p for _, ps in mem for p in ps]
        V = np.vstack([G.prim_vertices(p, 12) for p in prims]); zmin = float(V[:, 2].min())
        lowp = min(prims, key=lambda p: G.prim_vertices(p, 12)[:, 2].min())      # foot = the lowest primitive (shaft / trunk / leg)
        foot = G.prim_vertices(lowp, 12); foot = foot[foot[:, 2] <= zmin + 0.3]
        gz = R.ground_z(foot[:, :2]); gz = gz[np.isfinite(gz)]
        if not len(gz):
            continue
        depth = float(gz.max()) - zmin - EMBED   # keep a 2 cm embed (gold carry keeps contact, never a gap)
        if depth <= SUNK_MIN:
            continue
        ids = [o['id'] for o, _ in mem]
        if depth > BURY_MAX:
            log['sunk_too_deep'] += 1; log['ents'].append(dict(ids=ids[:6], action='sunk_too_deep', depth=round(depth, 2))); continue
        lg = lidar_z(foot[:, :2].mean(0))
        if lg is None and lgd is not None:
            lg = lgd.lg(foot[:, :2].mean(0))
        if lg is not None and zmin >= lg - LG_TOL:      # the bottom is at (or above) the measured ground: the slab is wrong, not the entity
            if True:
                log['sunk_lidar_suspect'] += 1; log['ents'].append(dict(ids=ids[:6], action='sunk_lidar_suspect', depth=round(depth, 2), lidar=round(lg, 2))); continue
        nveg = 0
        for o, _ in mem:
            if str(o.get('category', '')).lower() in GC.VEG:
                if GC.trunk_only(o, depth):
                    nveg += 1
                continue
            FG.shift_static(o, -depth)
            in_moved.add(o['id'])
        if all(isveg(o) for o, _ in mem) and not nveg:
            log['ents'].append(dict(ids=ids[:6], action='veg_no_trunk_kept', depth=round(depth, 2))); continue
        log['raised'] += 1; log['raised_veg_trunk'] += nveg
        moved_bb.append((V.min(0), V.max(0), depth, ids[0], zmin))
        log['ents'].append(dict(ids=ids[:6], action='raised', dz=round(depth, 3), n=len(mem), veg_trunk=nveg))
    for c in cl:      # every non-vegetation group is a possible host (dz 0 if not moved)
        V = np.vstack([G.prim_vertices(p, 12) for i in c for p in items[i][1]])
        if not any(items[i][0]['id'] in in_moved for i in c):
            hosts.append((V.min(0), V.max(0), 0.0, items[c[0]][0]['id'], float(V[:, 2].min())))
    # fixtures hanging next to a moved group (not touching it: heads / arms / signs with a mounting gap) follow it: any non-vegetation
    # entity whose bbox is within ATTACH (xy) of the group's bbox, overlaps it in z, hangs (bottom >= group bottom + HANG) and does not
    # stand on the ground itself (bottom > ground + HANG)
    HANG = 0.5
    if moved_bb:
        for o, ps in items:
            if o['id'] in in_moved or isveg(o):
                continue
            V = np.vstack([G.prim_vertices(p, 12) for p in ps]); lo, hi = V.min(0), V.max(0)
            g0 = R.ground_z(V[V[:, 2] <= lo[2] + 0.3][:, :2]); g0 = float(np.nanmax(g0)) if np.isfinite(g0).any() else -1e9
            if lo[2] - g0 <= HANG:
                continue
            best = None
            for blo, bhi, dz, gid, gz0 in moved_bb + hosts:
                if gid == o['id']: continue
                if lo[2] >= gz0 + HANG and np.all(lo[:2] <= bhi[:2] + ATTACH) and np.all(hi[:2] >= blo[:2] - ATTACH) and lo[2] <= bhi[2] + 0.5 and hi[2] >= blo[2]:
                    dd = float(np.linalg.norm(np.maximum(0, np.maximum(blo[:2] - hi[:2], lo[:2] - bhi[:2]))))
                    if best is None or dd < best[0]: best = (dd, blo, bhi, dz, gid, gz0)
            for _, blo, bhi, dz, gid, gz0 in ([best] if best and best[3] > 0 else []):
                if True:
                    FG.shift_static(o, -dz); in_moved.add(o['id']); log['mounted_followed'] += 1
                    log['ents'].append(dict(ids=[o['id']], action='mounted_followed', dz=round(dz, 3), group=gid)); break
    # floating groups: gold land_all unchanged
    fl = []
    log['land_all'] = FG.land_all(S, fl, key=a.key)
    log['land_all_items'] = [x for x in fl if x.get('action') in ('landed', 'land_blocked', 'ground_suspect_lidar', 'float_large_gap_logged')][:300]
    log['n_fix'] = log.get('pole_restore', 0) + log.get('veg_trunk_restore', 0) + log['raised'] + log['mounted_followed'] + log['land_all'].get('static_landed', 0) + log['land_all'].get('track_landed', 0)
    json.dump(S, open(os.path.join(a.out, 'scene.json'), 'w'))
    json.dump(log, open(os.path.join(a.out, 'm_support_reland_log.json'), 'w'), indent=1, default=str)
    print('RELAND', a.key, {k: v for k, v in log.items() if k not in ('ents', 'land_all_items')})


if __name__ == '__main__':
    main()
