

if __name__ == '__main__':
    import sys as _s
    _s.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _b
    _b.activate()
import argparse, json, math, os, sys, copy
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/house'))
import houselib as B2
from houselib import BV, G, L7, cat
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union

SHRUB_TOL, SHRUB_HMAX, SHRUB_NMIN, SHRUB_P, HEDGE_W = 0.4, 4.0, 8, 90, 1.0
LAYER_BIN, LAYER_REL = 0.5, 0.25
HEDGE_RGB = [0.33, 0.50, 0.28]

def mounted(S, E, i):

    fp = E[i]['fp'].buffer(0.3); g = E[i]['gmed'] if E[i]['gmed'] is not None else E[i]['z0']; out = []
    for j, o in enumerate(S['objects']):
        if j == i or j in E or G.is_flat_poly(o) or str(o.get('kind', '')).lower() in ('dynamic', 'human'): continue
        c = cat(o)
        if any(t in c for t in L7.VEG) or c in G.MOBILE: continue
        ps = G.prims_of(o, static_only=False)
        if not ps: continue
        try:

            if any(G.prim_zrange(p)[0] - g > 0.5 and G.footprint(p).intersects(fp) for p in ps): out.append(str(o.get("id")))
        except Exception:
            pass
    return out

def land_entity(o, zb):

    done = False
    for key in ('parts', 'boxes'):
        for p in o.get(key) or []:
            if 'center' not in p or 'size' not in p: continue
            if key == 'boxes' and p.get('frame', -1) not in (-1, None): continue
            c = p['center']; s = p['size']; top = float(c[2]) + abs(float(s[2])) / 2
            if top - zb <= 0.05: continue
            c[2] = round(0.5 * (top + zb), 4); s[2] = round(top - zb, 4); done = True
    if o.get('poly') and len(o['poly']) >= 3:
        P = np.asarray(o['poly'], float)
        if P.shape[1] >= 3:
            z0 = float(P[:, 2].min()); top = z0 + float(o.get('height') or 0)
            P[:, 2] = zb; o['poly'] = np.round(P, 4).tolist(); o['height'] = round(top - zb, 4); done = True
    return done

def step_corr(S, key, pre, P, C, log):
    Ld, GR, SC, E = pre
    Bl, C = B2.det_B(S, key, pre, P, C); Ci = C.buffer(-0.3); drop = set(); landed = []
    for b in Bl:
        i = b['i']; e = E[i]; reason = None
        if b['hit'] and not b['supported']: reason = 'corridor_unsupported'
        elif b['lift'] > B2.B_LIFT and not b['supported']: reason = 'float_unsupported'
        elif b['lift'] > B2.B_LIFT:
            if b['hit']: reason = 'float_supported_in_corridor'
            else:
                landed.append(dict(id=b['id'], kept='float_supported', lift=b['lift'], ev=b['ev'])); continue
        elif b['hit']:
            continue
        if reason is None: continue
        m = mounted(S, E, i)
        if m: log.setdefault('corr_kept_mounted', []).append(dict(id=b['id'], mounted=m[:5])); continue
        drop.add(i); log.setdefault('corr_drop', []).append(dict(id=b['id'], why=reason, road_m2=b['road_m2'], lift=b['lift'], ev=b['ev']))
    log['corr_landed'] = landed
    return drop

def step_vegwall(S, key, pre, P, log):
    Ld, GR, SC, E = pre
    Cl = B2.det_C(S, key, pre, P); drop = set(); new = []
    forb = unary_union([g for g in (SC.road_x, SC.camz, SC.lroad, SC.dyn) if g is not None and not g.is_empty])
    for c in Cl:
        i = c['i']; e = E[i]
        if mounted(S, E, i):
            log.setdefault('veg_kept_mounted', []).append(c['id']); continue
        idx = P.inside(e['fp'].buffer(0.7), e['z0'] - 0.5, e['z1'] + 0.5); idx = idx[P.veg[idx]] if len(idx) else idx
        cx, cy = e['fp'].centroid.coords[0]; g = GR.z(cx, cy)
        if g is None: g = e['gmed'] if e['gmed'] is not None else e['z0']
        hz = P.X[idx, 2] - g if len(idx) else np.zeros(0); hz = hz[(hz > -0.2) & (hz < e['H'] + 1.0)]
        hb = np.histogram(hz, bins=np.arange(0.0, 8.01, LAYER_BIN))[0]
        if len(hz) < SHRUB_NMIN or hb[:2].sum() < SHRUB_NMIN:

            log.setdefault('veg_kept_no_ground_layer', []).append(dict(id=c['id'], n=int(len(hz)), n_low=int(hb[:2].sum()))); continue
        drop.add(i)

        lo = hb[:int(2.5 / LAYER_BIN)]; pk = max(lo.max(), 1); j = 0
        while j < len(hb) and (hb[j] >= LAYER_REL * pk or j < 1): j += 1
        h = float(min(j * LAYER_BIN + SHRUB_TOL, SHRUB_HMAX)); h = max(h, 0.6)
        u, n, ur, nr = e['u'], e['n'], e['ur'], e['nr']; nm = 0.5 * (nr[0] + nr[1]); w = max(HEDGE_W, nr[1] - nr[0])
        side = L7.away_side(SC, e['fp'], n)
        ok = None
        for sh in np.arange(0.0, 1.51, 0.25):
            nr2 = (nm - w / 2 + side * sh, nm + w / 2 + side * sh); R = L7.rect(u, n, ur, nr2)
            if R.intersection(forb).area <= 0.3: ok = nr2; break
        if ok is None:
            log.setdefault('veg_drop', []).append(dict(id=c['id'], why='hedge_no_room')); continue
        ob = BV.block_entity_obb(u, n, ur, ok, g - 0.05, g + h)
        part = dict(shape='box', role='crown', rgb=HEDGE_RGB, **copy.deepcopy(ob))
        new.append(dict(id=f'{c["id"]}~hedge', category='shrub', kind='static', boxes=[dict(frame=-1, **ob)], parts=[part],
                        provenance=dict(src='m_bld2_ds vegwall', geometry='inferred', from_id=c['id'], why=c['why'], veg_n=int(len(hz)),
                                        height_rule='TREE-R2 shrub cap on the ground vegetation layer: min(layer top + 0.4, 4.0)')))
        log.setdefault('veg_hedge', []).append(dict(id=c['id'], h=round(h, 2), L=c['L'], vf=c['vf']))
    return drop, new

def step_vegbox(S, key, pre, P, log, TILE=8.0):

    Ld, GR, SC, E = pre
    VB = B2.det_VB(S, key); drop = set(); new = []
    forb = unary_union([g for g in (SC.road_x, SC.camz, SC.lroad, SC.dyn) if g is not None and not g.is_empty])
    for v in VB:
        i = v['i']; o = S['objects'][i]; tiles = []
        for p in o['parts']:
            c = np.asarray(p['center'], float); s = np.abs(np.asarray(p['size'], float)); Rm = np.asarray(p.get('R', np.eye(3)), float)
            u = Rm[:2, 0] / max(np.linalg.norm(Rm[:2, 0]), 1e-9); n = np.array([-u[1], u[0]])
            nu = max(1, int(math.ceil(s[0] / TILE))); nn = max(1, int(math.ceil(s[1] / TILE)))
            for a in range(nu):
                for b in range(nn):
                    u0 = -s[0] / 2 + a * s[0] / nu; n0 = -s[1] / 2 + b * s[1] / nn
                    cu = c[:2] @ u + u0 + s[0] / nu / 2; cn = c[:2] @ n + n0 + s[1] / nn / 2
                    tiles.append((u, n, (cu - s[0] / nu / 2, cu + s[0] / nu / 2), (cn - s[1] / nn / 2, cn + s[1] / nn / 2), c[2] - s[2] / 2, c[2] + s[2] / 2))
        k = 0; kept = 0
        for u, n, ur, nr, z0, z1 in tiles:
            Rt = L7.rect(u, n, ur, nr)
            idx = P.inside(Rt, z0 - 0.5, z1 + 1.0); idx = idx[P.veg[idx]] if len(idx) else idx
            cx, cy = Rt.centroid.coords[0]; g = GR.z(cx, cy)
            if g is None: g = z0
            hz = P.X[idx, 2] - g if len(idx) else np.zeros(0); hz = hz[hz > -0.2]
            if len(hz) < SHRUB_NMIN: continue
            lo = float(max(np.percentile(hz, 10), 0.0)); hi = float(np.percentile(hz, SHRUB_P)) + SHRUB_TOL
            if lo < 1.0: lo = 0.0; hi = min(hi, SHRUB_HMAX)
            hi = max(hi, lo + 0.6)
            sh = 1.0
            for _ in range(4):
                q = L7.rect(u, n, ((ur[0] + ur[1]) / 2 - sh * (ur[1] - ur[0]) / 2, (ur[0] + ur[1]) / 2 + sh * (ur[1] - ur[0]) / 2),
                            ((nr[0] + nr[1]) / 2 - sh * (nr[1] - nr[0]) / 2, (nr[0] + nr[1]) / 2 + sh * (nr[1] - nr[0]) / 2))
                if q.intersection(forb).area <= 0.3 or lo > 4.6: break
                sh *= 0.85
            else:
                continue
            cu = (ur[0] + ur[1]) / 2; cn = (nr[0] + nr[1]) / 2; cxy = u * cu + n * cn; ya = math.atan2(u[1], u[0]); ca, sa = math.cos(ya), math.sin(ya)
            size = [round(float(sh * (ur[1] - ur[0]) * 1.1), 3), round(float(sh * (nr[1] - nr[0]) * 1.1), 3), round(hi - lo, 3)]
            ctr = [round(float(cxy[0]), 3), round(float(cxy[1]), 3), round(float(g + (lo + hi) / 2), 3)]
            R3 = [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]
            new.append(dict(id=f'{v["id"]}~vb{k}', category=o.get('category', 'vegetation'), kind='static',
                            boxes=[dict(frame=-1, center=ctr, size=size, R=R3)],
                            parts=[dict(shape='ell', center=ctr, size=size, R=R3, role='crown', rgb=HEDGE_RGB)],
                            provenance=dict(src='m_bld2_ds vegbox', geometry='fitted', from_id=v['id'], veg_n=int(len(hz)),
                                            rule='box vegetation -> per-tile LiDAR crowns (p10..p90+0.4; ground layer capped 4 m)')))
            k += 1; kept += 1
        drop.add(i); log.setdefault('vegbox', []).append(dict(id=v['id'], size=v['size'], tiles=len(tiles), crowns=kept))
    return drop, new

H_DMIN, H_LMIN, H_BREAK, H_BIN, H_DMIN2 = 8.0, 4.0, 2.0, 1.0, 4.5

def house_forb(S, key, SC, E, skip):
    sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/bldb'))
    parts = [SC.road_x, SC.camz, SC.camx, SC.dyn, SC.lroad, B2.map_regions(key)]
    for P_, hw in B2._lines(key): parts.append(LineString(P_).buffer(hw))
    if not SC.walk.is_empty: parts.append(SC.walk.buffer(-0.3))
    for i, o in enumerate(S['objects']):
        if i in skip or G.is_flat_poly(o) or str(o.get('kind', '')).lower() in ('dynamic', 'human'): continue
        ps = G.prims_of(o, static_only=False)
        if not ps: continue
        veg = any(t in cat(o) for t in L7.VEG)
        try:
            z0 = min(G.prim_zrange(p)[0] for p in ps)
            for p in ps:
                if veg and G.prim_zrange(p)[0] > z0 + 1.5: continue
                parts.append(G.footprint(p).buffer(0.3 if veg else 0.2))
        except Exception:
            pass
    parts = [p for p in parts if p is not None and not p.is_empty]
    return unary_union(parts).buffer(0) if parts else Polygon()

def fit_rect(u, n, ur, nr, side, forb, dmin):

    ur = list(ur); nr = list(nr)
    if nr[1] - nr[0] < H_DMIN:
        if side > 0: nr[1] = nr[0] + H_DMIN
        else: nr[0] = nr[1] - H_DMIN
    for _ in range(200):
        R = L7.rect(u, n, ur, nr); bad = R.intersection(forb).area
        if bad <= 0.3: break
        best = None
        for k, (arr, j, d) in enumerate(((ur, 0, 0.25), (ur, 1, -0.25), (nr, 0, 0.25), (nr, 1, -0.25))):
            t = list(arr); t[j] += d
            R2 = L7.rect(u, n, t if arr is ur else ur, t if arr is nr else nr); b2 = R2.intersection(forb).area
            if best is None or b2 < best[0]: best = (b2, arr, j, d)
        best[1][best[2]] += best[3]
        if ur[1] - ur[0] < H_LMIN or nr[1] - nr[0] < dmin: return None
    else:
        return None
    return tuple(ur), tuple(nr)

def step_house(S, key, pre, P, log):
    Ld, GR, SC, E = pre
    Al = B2.det_A(S, key, pre, P); osm = [f for f in B2.map_fps(SC, key) if f.area >= 30]
    drop = set(); new = []
    if not Al: return drop, new
    forb0 = house_forb(S, key, SC, E, {a['i'] for a in Al})
    sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/bldr'))
    import m_bldr_ds_v18 as R18
    GG = R18.GGrid(R18.load_evidence(key, Ld)[1])
    placed = []
    for a in Al:
        i = a['i']; e = E[i]; u, n, ur = e['u'], e['n'], e['ur']; side = L7.away_side(SC, e['fp'], n)
        if mounted(S, E, i):
            log.setdefault('house_kept_mounted', []).append(a['id']); continue
        g0 = e['gmed'] if e['gmed'] is not None else e['z0']
        rects = []; src = None
        osm_all = B2.map_fps(SC, key); fps = [osm_all[j] for j in a.get('fpi', [])]
        if len(fps) < 2 and a['slab']:
            fps = []
            for f in osm:
                if f.distance(e['fp']) > 15.0: continue
                q = np.asarray(f.exterior.coords); pu = q @ u
                ov = min(pu.max(), ur[1]) - max(pu.min(), ur[0])
                if ov >= 0.5 * (pu.max() - pu.min()) and ov >= 5.0: fps.append(f)
        if len(fps) >= 2 or (fps and (a['slab'] or a.get('shallow'))):
            src = 'map_footprint'
            for f in fps:
                fu, fn, fur, fnr = L7.axes(f); fs = L7.away_side(SC, f, fn)
                rects.append((fu, fn, fur, fnr, fs, f))
        else:
            src = 'lidar_breaks'
            runs = B2.facade_runs(P, e, g0) or [(ur[0], ur[1])]
            nr = e['nr']
            for r in runs:
                rects.append((u, n, r, nr, side, None))
        blocks = []
        for fu, fn, fur, fnr, fs, f in rects:
            forb = unary_union([forb0] + [b.buffer(0.1) for b in placed]) if placed else forb0
            fit = None
            for ss, dm in ((fs, H_DMIN), (fs, max(H_DMIN2, e['H'] / 2.5)), (-fs, H_DMIN), (-fs, max(H_DMIN2, e['H'] / 2.5))):
                fit = fit_rect(fu, fn, fur, fnr, ss, forb, dm)
                if fit is not None: break
            if fit is None: continue
            R = L7.rect(fu, fn, *fit)
            zb = BV.base_z(GR, Ld, R, None)
            cz = GG(np.asarray(R.exterior.coords)[:-1]); cz = float(np.min(cz)) - 0.1 if len(cz) else None
            zb = min([z for z in (zb, cz) if z is not None]) if (zb is not None or cz is not None) else g0 - 0.1
            idx = P.inside(R, zb + 1.5, zb + 40.0); idx = idx[P.st[idx]] if len(idx) else idx
            top = float(np.percentile(P.X[idx, 2], 95)) if len(idx) >= 30 else e['z1']
            top = max(top, zb + 3.0)
            blocks.append((fu, fit[0], fit[1], zb, top)); placed.append(R)
        if not blocks:
            log.setdefault('house_noroom', []).append(a['id']); continue
        drop.add(i)
        for k, (fu, fur, fnr, zb, top) in enumerate(blocks):
            new.append(BV.block_entity(f'{a["id"]}~h{k}', [(fu, fur, fnr, zb, top)], 'bld2 house ' + src,
                                       dict(from_id=a['id'], rule='house slab split (footprints / LiDAR breaks), depth >= 8 m')))
            new[-1]['provenance']['src'] = 'm_bld2_ds house ' + src
        log.setdefault('house_split', []).append(dict(id=a['id'], src=src, n=len(blocks), L=a['L'], D=a['D'], span=a['span']))
    if drop and os.environ.get("HOUSE_ORPHAN") == "1":

        nb = []
        for o in new:
            for p in G.prims_of(o, static_only=False):
                try: nb.append((G.footprint(p).buffer(0.1), G.prim_zrange(p)[1]))
                except Exception: pass
        oldfp = unary_union([E[i]["fp"] for i in drop]).buffer(1.0)
        gz = min((E[i]["gmed"] if E[i]["gmed"] is not None else E[i]["z0"]) for i in drop)
        for _pass in range(3):
          nd0 = len(drop)
          for j, o in enumerate(S["objects"]):
            if j in drop: continue
            if j in E or G.is_flat_poly(o) or str(o.get("kind", "")).lower() in ("dynamic", "human"): continue
            c = cat(o); oid = str(o.get("id", ""))
            if not (c in ("other_object", "panel", "window", "sign", "facade detail") or oid.startswith("panel")): continue
            ps = G.prims_of(o, static_only=False)
            if not ps: continue
            try:
                fo = unary_union([G.footprint(p) for p in ps]); zb = min(G.prim_zrange(p)[0] for p in ps)
            except Exception:
                continue
            gl = GR.z(fo.centroid.x, fo.centroid.y); gl = gz if gl is None else min(gl, gz)
            if fo.intersects(oldfp) and not any(fo.intersects(f) and zt >= zb for f, zt in nb) and zb - gl > 0.5:
                drop.add(j); log.setdefault("house_orphan_drop", []).append(dict(id=oid, cat=c, lift=round(zb - gl, 2)))
                oldfp = oldfp.union(fo.buffer(0.3))
          if len(drop) == nd0: break
    log["n_split"] = len(log.get("house_split", [])); log["house_fpr"] = B2.A_FPR
    return drop, new

def gfill(S0, S2, key, pre, dropped_fp, log):

    sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/bldr'))
    import m_bldr_ds_v18 as R
    Ld, GR, SC, E = pre
    Xb, Xg, _ = R.load_evidence(key, Ld); GG = R.GGrid(Xg)
    SC.mapdrv = R.map_drivable(key); SC.dropped_fp = dropped_fp
    R.STEPS[:] = ['gfill', 'gfill2']
    lg = {}; S3 = R.ground_fill(S0, S2, (Ld, GR, SC, GG), lg)
    for o in S3['objects'][len(S2['objects']):]:
        o['id'] = o['id'].replace('bldr_gfill', 'bld2_gfill'); o['provenance'] = 'fitted: BLD-2 ground fill where a removed / reshaped building stood (scene / LiDAR ground z)'
    log['gfill'] = lg.get('gfill')
    return S3

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--key', required=True); ap.add_argument('--steps', default='corr,vegwall')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.inp)); steps = a.steps.split(','); log = dict(key=a.key, inp=a.inp, steps=steps)
    pre = B2.analyse(S, a.key); P = B2.Pts(a.key); C = None
    drop = set(); new = []
    if 'house' in steps:
        d, n = step_house(S, a.key, pre, P, log); drop |= d; new += n
    if 'vegwall' in steps:
        Ld, GR, SC, E = pre
        d, n = step_vegwall(S, a.key, (Ld, GR, SC, {i: e for i, e in E.items() if i not in drop}), P, log); drop |= d; new += n
    if 'vegbox' in steps:
        d, n = step_vegbox(S, a.key, pre, P, log); drop |= d; new += n
    if 'corr' in steps:
        Ld, GR, SC, E = pre
        C = B2.corridor(SC, a.key, S)
        E2 = {i: e for i, e in E.items() if i not in drop}
        drop |= step_corr(S, a.key, (Ld, GR, SC, E2), P, C, log)
    S0 = json.load(open(a.inp))
    S['objects'] = [o for i, o in enumerate(S['objects']) if i not in drop] + new
    if drop and 'nogfill' not in steps:
        Ld, GR, SC, E = pre
        S = gfill(S0, S, a.key, pre, unary_union([E[i]['fp'] for i in drop if i in E]), log)
    log['n_drop'] = len(drop); log['n_new'] = len(new); log['n_landed'] = 0
    log['changed'] = bool(drop or new or log['n_landed'])
    json.dump(S, open(f'{a.out}/scene.json', 'w'))
    json.dump(log, open(f'{a.out}/bld2_log.json', 'w'), indent=1, default=float)
    print('m_bld2_ds', a.key, 'drop', len(drop), 'new', len(new), 'landed', log['n_landed'])

if __name__ == '__main__':
    main()
