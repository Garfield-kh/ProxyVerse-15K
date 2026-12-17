#!/usr/bin/env python
"""gr13_step_gv (GROUNDVEH: = gr13_step.py of the lane + carry1/carry3 track contact rule m_ground_carry_trk_gv).  gr13_step.py (G14-gr13): in-process steps of lane GR13 that the gold scripts ran as separate CLIs on module functions.
  raw    --ver v14|v10 --in IN --key K --out O [--guard]  : GR1 rebuild only (gold GR1/GR3 'raw'), no carry/reland
  carry1 --in S --ref REF --out O                         : GR1 m_ground_carry (DS port m_ground_carry_ds, G12)
  carry3 --in S --ref REF --out O                         : GR3 m_ground_carry (DS port m_ground_carry3_ds)
  reland --in S --ref REF --key K --out O [--guard]       : gold-code m_ground_reland.fix(ref = DS lane input) (+ guard G2 floaters)
REF is always the lane's IN_SCENE (DS scene).  Runs under the DS generator boundary."""
import os
if __name__ == '__main__':
    import sys as _s
    _s.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _b
    _b.activate()
import argparse, copy, json, os, sys, time
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
for _p in (D + '/harness_gold_v3/ds/lanes/GR13camv4/mods', D + '/g4/code/modules_ds', D + '/g4/g13/mods',
           (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--ref'); ap.add_argument('--key'); ap.add_argument('--ver', default='v14'); ap.add_argument('--guard', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    s = json.load(open(a.inp))
    if a.cmd == 'raw':
        if a.ver in ('v14', 'v14k', 'v14ng'):
            import m_ground_rebuild_gr13_ds as RB
            RB.GUARD[0] = a.guard and a.ver in ('v14', 'v14k'); RB.G1_ON[0] = a.ver == 'v14'
        else:
            import m_ground_rebuild_v10_ds_v4 as RB   # GROUNDFIX-2 v4
        s, log = RB.rebuild(copy.deepcopy(s), a.key); log['gr13_ver'] = a.ver; log['gr13_guard'] = bool(RB.GUARD[0]) if a.ver != 'v10' else False; log['gr13_g1'] = a.ver == 'v14'
        json.dump(log, open(f'{a.out}/m_ground_rebuild_log.json', 'w'), indent=1, default=str)
        out = dict(pieces=log.get('pieces'), status=log.get('status'), secs=log.get('secs'), cwgap=(log.get('guard_G3_cwgap') or {}).get('n'),
                   kerbs=(log.get('guard_G3_cwgap') or {}).get('kerbs'))
    elif a.cmd in ('carry1', 'carry3'):
        ref = json.load(open(a.ref))
        GC = __import__('m_ground_carry_ds' if a.cmd == 'carry1' else 'm_ground_carry3_ds'); sys.path.insert(0, D + '/g4/groundveh'); import m_ground_carry_trk_gv as _GV; GC.carry = _GV.wrap(GC)  # GROUNDVEH track contact rule
        out = GC.carry(s, ref); json.dump(out, open(f'{a.out}/m_ground_carry_log.json', 'w'), indent=1, default=str)
    elif a.cmd == 'reland':
        ref = json.load(open(a.ref))
        import m_ground_reland as RL                      # gold CODE (final121_v2/modules), unchanged
        s, out = RL.fix(s, dict(key=a.key, ref=ref))
        if a.guard:
            import m_ground_rebuild_gr13_ds as RB
            out['guard_G2'] = RB.land_new_floaters(s, ref)
        json.dump(out, open(f'{a.out}/m_ground_reland_log.json', 'w'), indent=1, default=str)
    elif a.cmd == 'residue':
        # DS adaptation: ground residue of the DS base outside the rebuild region (old gfill / f16 apron slabs that the gold CANDIDATE base
        # had already passed through its v2 ORDER chain) -> the same gold-code fixers of that chain: m_ground_tri.fix (D42/D74 fans /
        # slivers -> 2 m lattice retile) then m_slab_thin.fix restricted to D46 (as ORDER 'm_slab_thin --only D46'; D47 never removed).
        import m_ground_tri as T_, m_slab_thin as MS_
        s, l1 = T_.fix(s, dict(key=a.key))
        r = MS_.fix(s, dict(key=a.key, only={'D46'}))
        s, l2 = (r if isinstance(r, tuple) else (r, {}))
        out = dict(tri={k: l1.get(k) for k in ('hits', 'by_kind', 'replaced', 'pieces', 'after_hits')},
                   slab={k: l2.get(k) for k in ('steep_rez', 'steep_removed', 'steep_kept', 'panel_removed', 'panel_logged_only')})
        # D46 slabs (per slab and per plate) and D45 pieces still left (old base ground) + every ground piece sharing a vertex with them -> --extra for m_ground_lidar_fix_res_ds
        import w2lib as W2_
        LL_ = MS_.lidar(a.key); left = MS_.steep_ground(s, LL_); hid = {str(s['objects'][h['i']]['id']) for h in left}
        for h in MS_.steep_plates(s, LL_):                                                              # D46 as quick_chk groups it
            g_ = [str(x) for x in ([h.get('id')] + list(h.get('members') or [])) if x is not None]
            hid |= set(g_) | {str(o.get('id')) for o in s['objects'] if any(str(o.get('id', '')).startswith(x + '~t') for x in g_)}
        import m_ground_z as MZ_
        hid |= {str(h.get('id')) for h in MZ_.detect(json.loads(json.dumps(s)), dict(key=a.key)) if h.get('id') is not None}   # D45 pieces
        vk = lambda v: (round(float(v[0]), 3), round(float(v[1]), 3))
        P_ = lambda o: (json.loads(o['poly']) if isinstance(o['poly'], str) else o['poly'])
        hv = {vk(v) for o in s['objects'] if str(o.get('id')) in hid for v in P_(o)}
        ext = set(hid)
        for o in s['objects']:
            if W2_.is_ground_poly(o) and not o.get('height') and any(vk(v) in hv for v in P_(o)):
                ext.add(str(o.get('id')))
        json.dump(sorted(ext), open(f'{a.out}/extra_ids.json', 'w')); out['d46_left'] = len(hid); out['extra'] = len(ext)
        json.dump(dict(out, slab_items=l2.get('items', [])[:200]), open(f'{a.out}/residue_log.json', 'w'), indent=1, default=str)
    elif a.cmd == 'fix3':
        # G14-gr13 dev2: three generic follow-ups of the rebuild, each only for hits that are NEW vs the lane input (--ref):
        #  P  D46 plates left after the residue pass (tiled old cells judged as one plate): every plate vertex is set to its LiDAR ground
        #     (D46 rule's own reference); vertices without LiDAR take the median of the plate's LiDAR-confirmed vertices; the z is written
        #     to every ground piece sharing the vertex (no cracks).  Drivable categories are left alone (vehicles stand on them).
        #  S  D49 OFF_GROUND solids that had ground under them in --ref but none after the rebuild: the hole is filled with ground of the
        #     surrounding class at the surrounding ground height (no skirt at the entity bottom -> no terrain in drivable, no poke).
        #  E  vegetation solids (shrub / hedge / plant / vegetation, not trees) that newly sit on the ego corridor (camera path +- 1.2 m,
        #     < 4.5 m clearance) because the corrected ground no longer hides them: the ego vehicle drove there -> removed (logged).
        import numpy as np
        import m_slab_thin as MS_, m_float_out as MF_, w2lib as W2_
        from w2lib import G as G_
        ref = json.load(open(a.ref)); L_ = MS_.lidar(a.key); out = dict(P=[], S=[], E=[])
        P_ = lambda o: (json.loads(o['poly']) if isinstance(o['poly'], str) else o['poly'])
        vk = lambda v: (round(float(v[0]), 3), round(float(v[1]), 3))
        DRV = ('road', 'parking', 'carpark', 'drivable_area', 'lane', 'crosswalk', 'marking', 'lane_marking', 'ped_crossing')
        for _ in range(3):
            hits = MS_.steep_plates(s, L_)
            if not hits:
                break
            occ = {}
            for j, o in enumerate(s['objects']):
                if W2_.is_ground_poly(o):
                    o['poly'] = [list(map(float, v)) for v in P_(o)]
                    for t, v in enumerate(o['poly']):
                        occ.setdefault(vk(v), []).append((j, t))
            for h in hits:
                g_ = [str(x) for x in ([h.get('id')] + list(h.get('members') or [])) if x is not None]
                js = [j for j, o in enumerate(s['objects']) if W2_.is_ground_poly(o) and (str(o.get('id')) in g_ or any(str(o.get('id', '')).startswith(x + '~t') for x in g_))]
                if not js or any(str(s['objects'][j].get('category', '')).lower() in DRV for j in js):
                    out['P'].append(dict(id=h.get('id'), action='kept (drivable or empty)')); continue
                ks = {vk(v) for j in js for v in s['objects'][j]['poly']}
                lz = {k: L_.ground_z(np.array(k, float)) for k in ks}
                conf = [z for z in lz.values() if z is not None]
                if not conf:                                         # no LiDAR on the plate: small cell (<= gold CELL_MAX) levelled at
                    from shapely.geometry import Polygon as Pg_          # the median of its own vertices (gold m_slab_thin small-cell rule)
                    ar = sum(Pg_(np.asarray(s['objects'][j]['poly'])[:, :2]).buffer(0).area for j in js)
                    if ar > MS_.CELL_MAX:
                        out['P'].append(dict(id=h.get('id'), action='kept (no LiDAR, large)')); continue
                    conf = [float(np.median([v[2] for j in js for v in s['objects'][j]['poly']]))]; lz = {k: None for k in ks}
                med = float(np.median(conf))
                for k in ks:
                    z = lz[k] if lz[k] is not None else med
                    for j, t in occ.get(k, []):
                        s['objects'][j]['poly'][t][2] = round(float(z), 4)
                out['P'].append(dict(id=h.get('id'), action='pinned to LiDAR', verts=len(ks), lidar=len(conf)))
        old = {h['id'] for h in MF_.off_ground(ref)}
        new = [h for h in MF_.off_ground(s) if h['id'] not in old]
        if new:                                              # support fill: the hole under the solid (footprint + 1 m, minus the
            import m_ground_rebuild_ds as RB_                # existing ground) is closed with ground of the class that surrounds it,
            from scipy.spatial import cKDTree                # vertex z interpolated from the surrounding ground vertices (IDW, 4 nn)
            from shapely.geometry import Polygon as Pg_
            from shapely.ops import unary_union as UU_
            GP = [o for o in s['objects'] if W2_.is_ground_poly(o)]
            GV = np.vstack([np.asarray(P_(o), float)[:, :3] for o in GP]); kd = cKDTree(GV[:, :2])
            def zf(xy):
                xy = np.atleast_2d(xy); d, j = kd.query(xy, k=4); w = 1.0 / np.maximum(d, 0.05)
                return (GV[j, 2] * w).sum(1) / w.sum(1)
            GU = W2_.ground_union(s); byid = {o['id']: o for o in s['objects']}; added = []
            from shapely.geometry import shape as shp_
            mp_ = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map/') + a.key + '.json'
            try:
                DRV_GT = shp_(json.load(open(mp_))['regions']['drivable_area']).buffer(0)
            except Exception:
                DRV_GT = None
            for h in new:
                o = byid[h['id']]; ps = G_.prims_of(o, static_only=False)
                zb = min(G_.prim_zrange(p)[0] for p in ps); F = UU_([G_.footprint(p).buffer(0) for p in ps if G_.prim_zrange(p)[0] <= zb + 0.5])
                hole = F.buffer(1.0).difference(GU)
                if hole.is_empty:
                    continue
                ring = F.buffer(2.5)
                cand = [(Pg_(np.asarray(P_(g))[:, :2]).buffer(0).intersection(ring).area, g) for g in GP]
                cand = [c for c in cand if c[0] > 0]
                RDC = ('road', 'parking', 'carpark', 'drivable_area', 'lane')
                rc_ = [c for c in cand if str(c[1].get('category', '')).lower() in RDC]
                tmpl_r = max(rc_, key=lambda c: c[0])[1] if rc_ else None      # pieces inside the official drivable polygon take road
                if tmpl_r is None:                                             # (nearest road piece when none touches the ring)
                    rd_ = [g for g in GP if str(g.get('category', '')).lower() in RDC]
                    if rd_:
                        tmpl_r = min(rd_, key=lambda g: Pg_(np.asarray(P_(g))[:, :2]).buffer(0).distance(hole))
                if not cand:
                    continue
                tmpl = max(cand, key=lambda c: c[0])[1]; n = 0
                for q in RB_.polys(hole, 0.01):
                    for c in RB_.convex_pieces(q):
                        r = RB_.ring_z(c, zf)
                        if r is None:
                            continue
                        T_ = tmpl_r if (tmpl_r is not None and DRV_GT is not None and DRV_GT.intersection(c).area > 1e-3) else tmpl
                        g = dict(T_); g['id'] = f"gr13fill_{h['id']}_{n}"; g['poly'] = [[float(v[0]), float(v[1]), round(float(v[2]), 4)] for v in r]
                        g['gr13_note'] = 'support fill under ' + str(h['id']); s['objects'].append(g); n += 1
                added.append(dict(id=h['id'], pieces=n, category=tmpl.get('category')))
            out['S'] = added; out['S_after'] = [h['id'] for h in MF_.off_ground(s) if h['id'] in {x['id'] for x in new}]
        cam = np.array([[f['c2w'][0][3], f['c2w'][1][3]] for f in s['frames']])
        from shapely.geometry import LineString
        cor = LineString(cam).buffer(1.2) if len(cam) > 1 else None
        VEGC = ('shrub', 'bush', 'hedge', 'plant', 'vegetation')
        if cor is not None:
            Rr = G_.Raster(dict(s, objects=[o for o in s['objects'] if W2_.is_ground_poly(o)]), res=0.5)
            Ro = G_.Raster(dict(ref, objects=[o for o in ref['objects'] if W2_.is_ground_poly(o)]), res=0.5)
            def on_cor(o, R):
                ps = G_.prims_of(o, static_only=False)
                for p in ps:
                    try:
                        fp = G_.footprint(p).buffer(0); zr = G_.prim_zrange(p)
                    except Exception:
                        continue
                    if fp.is_empty or zr[1] - zr[0] < 1.0 or fp.intersection(cor).area < 0.5:
                        continue
                    gz = R.ground_z(np.array([[fp.centroid.x, fp.centroid.y]]))[0]
                    if np.isfinite(gz) and zr[0] > gz + 4.5:
                        continue
                    return True
                return False
            refd = {o.get('id'): o for o in ref['objects']}; keepo = []
            for o in s['objects']:
                c = str(o.get('category', '')).lower()
                if str(o.get('kind', '')).lower() != 'static' or not any(t in c for t in VEGC) or 'tree' in c:
                    keepo.append(o); continue
                if on_cor(o, Rr) and not (o.get('id') in refd and on_cor(refd[o.get('id')], Ro)):
                    out['E'].append(dict(id=o.get('id'), category=o.get('category'))); continue
                keepo.append(o)
            s['objects'] = keepo
        #  K  (disabled: KEEP_DZ = 0 -> no-op; it disconnected fixtures on 1048 and did not clear its D15) keep z: a static solid (not building / track / ground / human) that carry / reland raised by 0 < dz < KEEP_DZ although it
        #     was standing in --ref keeps its --ref height (small ground corrections do not lift fixtures off their measured position).
        sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix'))
        import f16_ground as FG_
        KEEP_DZ = 0.0; refd = {o.get('id'): o for o in ref['objects']}; out['K'] = []
        def zb_(o):
            try:
                ps = FG_._static_prims(o)
                return float(np.vstack([G_.prim_vertices(p) for p in ps])[:, 2].min()) if ps else None
            except Exception:
                return None
        for o in s['objects']:
            if FG_.track(o) or G_.is_flat_poly(o) or FG_.is_bld(o) or str(o.get('kind', '')).lower() in ('stuff', 'human') or o.get('id') not in refd:
                continue
            z1, z0 = zb_(o), zb_(refd[o.get('id')])
            if z1 is None or z0 is None:
                continue
            dz = z1 - z0
            if 1e-3 < dz < KEEP_DZ:
                import m_ground_carry_ds as GCK_
                if str(o.get('category', '')).lower() in GCK_.VEG and GCK_.trunk_only(o, -dz):
                    rule = 'trunk foot back'                  # vegetation: only the trunk foot returns, crown stays (as carry moved it)
                else:
                    FG_.shift_static(o, -dz); rule = 'shift back'
                out['K'].append(dict(id=o.get('id'), dz=round(-dz, 3), rule=rule))
        json.dump(out, open(f'{a.out}/fix3_log.json', 'w'), indent=1, default=str)
    else:
        raise SystemExit('unknown cmd ' + a.cmd)
    json.dump(s, open(f'{a.out}/scene.json', 'w'))
    print(json.dumps(dict(cmd=a.cmd, secs=round(time.time() - t0, 1), log=out), default=str)[:2000])


if __name__ == '__main__':
    main()
