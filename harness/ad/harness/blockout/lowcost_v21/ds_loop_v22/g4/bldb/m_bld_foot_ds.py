

if __name__ == '__main__':
    import sys as _s
    _s.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _b
    _b.activate()
import argparse, json, math, os, sys
import numpy as np
H = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3')
sys.path.insert(0, f'{H}/ds/bldv')
import m_bldv_ds as BV
from m_bldv_ds import W, L7, G
import shapely
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import unary_union
from shapely import affinity
from scipy.spatial import cKDTree
from scipy import ndimage as ndi

WGEO = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/bldb/wgeo')
ROI, AMIN, ROADMAX = 70.0, 15.0, 0.40
SNAP_T, SNAP_DT, SNAP_R, SNAP_DR, BAND, TRUNC, NMIN = 2.0, 0.25, 5.0, 1.0, 3.5, 1.5, 40
FILL, RES, RMIN_A, RMIN_W, NRECT = 0.80, 0.5, 16.0, 4.5, 3
import re
DRIVE_RE = re.compile(r'road|drivable|lane|crosswalk|ped_crossing|marking|carpark|parking|stop_line', re.I)
GT360 = (__import__("os").environ["V2B_PROJ"] + '/labels/_multiview_v24')
STOREY, DEF_FL = 3.0, 3

def bld_points(key):
    import mat360
    f = mat360.sem_path(key, f'{W.STG}/{key}/materials/points_static_sem.npz')
    d = np.load(f); cls = [str(x) for x in d['seg_classes']]
    m = np.isin(d['sem'], [i for i, c in enumerate(cls) if c == 'building'])
    return d['xyz'][m].astype(float)

def load_fps(SC, key):
    if key.startswith('nuscenes'):
        O = SC.load_osm(); return [(g, None) for g in O], dict(SC.osm_info or {}, source='OSM')
    f = f'{WGEO}/{key}.json'
    if not os.path.exists(f): return [], dict(error='no wgeo file')
    d = json.load(open(f))
    out = []
    nfs = d.get('num_floors') or [None] * len(d.get('polys', []))
    for r, h, nf in zip(d.get('polys', []), d.get('heights', []), nfs):
        if h is None and nf: h = STOREY * float(nf)
        if len(r) < 3: continue
        g = Polygon(np.asarray(r, float)[:, :2]).buffer(0)
        if g.geom_type == 'MultiPolygon': g = max(g.geoms, key=lambda x: x.area)
        if not g.is_empty and g.area > 4: out.append((g, h))
    return out, dict(d.get('info') or {}, source='Overture', error=d.get('error'))

def edge_raster(poly, pad):
    x0, y0, x1, y1 = poly.bounds; x0 -= pad; y0 -= pad; x1 += pad; y1 += pad
    r = 0.1; nx, ny = int((x1 - x0) / r) + 2, int((y1 - y0) / r) + 2
    M = np.ones((nx, ny), bool)
    for ring in [poly.exterior] + list(poly.interiors):
        P = np.asarray(ring.coords)
        for a, b in zip(P[:-1], P[1:]):
            L = np.linalg.norm(b - a); k = max(2, int(L / 0.05))
            q = a + (b - a) * np.linspace(0, 1, k)[:, None]
            ij = ((q - [x0, y0]) / r).astype(int); M[ij[:, 0], ij[:, 1]] = False
    D = ndi.distance_transform_edt(M) * r
    return D, (x0, y0, r)

def snap(poly, X):

    c = np.asarray(poly.centroid.coords[0]); D, (x0, y0, r) = edge_raster(poly, SNAP_T + BAND + 1)
    nx, ny = D.shape
    def score(dx, dy, rd):

        a = math.radians(-rd); ca, sa = math.cos(a), math.sin(a)
        Q = X - c - [dx, dy]; Q = np.c_[ca * Q[:, 0] - sa * Q[:, 1], sa * Q[:, 0] + ca * Q[:, 1]] + c
        ij = ((Q - [x0, y0]) / r).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)
        d = np.full(len(Q), TRUNC); d[ok] = np.minimum(D[ij[ok, 0], ij[ok, 1]], TRUNC)
        return float(d.mean())
    s0 = score(0, 0, 0); best = (s0, 0.0, 0.0, 0.0)
    ts = np.arange(-SNAP_T, SNAP_T + 1e-6, SNAP_DT); rs = np.arange(-SNAP_R, SNAP_R + 1e-6, SNAP_DR)
    for rd in rs:
        for dx in ts:
            for dy in ts:
                s = score(dx, dy, rd) + 0.01 * math.hypot(dx, dy) + 0.004 * abs(rd)
                if s < best[0]: best = (s, dx, dy, rd)
    return best[1], best[2], best[3], s0, best[0]

def apply_snap(poly, dx, dy, rd):
    c = poly.centroid
    return affinity.translate(affinity.rotate(poly, rd, origin=c), dx, dy)

def obb_frame(poly):
    u, n, ur, nr = L7.axes(poly); return u, n

def rects_of(poly, u, n):

    P = np.asarray(poly.exterior.coords); pu, pn = P @ u, P @ n
    obb = ((pu.min(), pu.max()), (pn.min(), pn.max()))
    if poly.area >= FILL * (obb[0][1] - obb[0][0]) * (obb[1][1] - obb[1][0]): return [obb]
    nu = int((obb[0][1] - obb[0][0]) / RES) + 1; nn = int((obb[1][1] - obb[1][0]) / RES) + 1
    gu = obb[0][0] + (np.arange(nu) + 0.5) * RES; gn = obb[1][0] + (np.arange(nn) + 0.5) * RES
    UU, NN = np.meshgrid(gu, gn, indexing='ij'); XY = UU[..., None] * u + NN[..., None] * n
    M = shapely.contains_xy(poly, XY[..., 0], XY[..., 1])
    out = []; tot = M.sum()
    for _ in range(NRECT):
        if M.sum() < RMIN_A / RES ** 2: break

        h = np.zeros(nn, int); best = (0, None)
        for i in range(nu):
            h = np.where(M[i], h + 1, 0); st = []
            for j in range(nn + 1):
                cur = h[j] if j < nn else 0; s = j
                while st and st[-1][1] >= cur:
                    s, hh = st.pop(); a = hh * (j - s)
                    if a > best[0]: best = (a, (i - hh + 1, i + 1, s, j))
                st.append((s, cur))
        a, rc = best
        if rc is None or a * RES ** 2 < max(RMIN_A, 0.15 * tot * RES ** 2): break
        i0, i1, j0, j1 = rc; M[i0:i1, j0:j1] = False
        out.append(((obb[0][0] + i0 * RES, obb[0][0] + i1 * RES), (obb[1][0] + j0 * RES, obb[1][0] + j1 * RES)))
    return out or [obb]

def shrink(u, n, ur, nr, forb, tol=0.3, step=0.25):
    ur, nr = list(ur), list(nr)
    for _ in range(400):
        R = L7.rect(u, n, ur, nr)
        if forb.is_empty: return ur, nr
        ov = R.intersection(forb).area
        if ov <= tol: return ur, nr
        if ur[1] - ur[0] < RMIN_W or nr[1] - nr[0] < RMIN_W: return None
        best = None
        for k, (arr, side) in enumerate(((ur, 0), (ur, 1), (nr, 0), (nr, 1))):
            t = list(arr); t[side] += step if side == 0 else -step
            R2 = L7.rect(u, n, t if k < 2 else ur, nr if k < 2 else t)
            o2 = R2.intersection(forb).area
            if best is None or o2 < best[0]: best = (o2, k, t)
        if best[1] < 2: ur = best[2]
        else: nr = best[2]
    return None

def drivable_reg(S):

    gs = []
    for o in S['objects']:
        c = str(o.get('category', ''))
        if G.is_flat_poly(o) and DRIVE_RE.search(c) and not re.search(r'side|walk|curb', c, re.I) and o.get('poly') and len(o['poly']) >= 3:
            g = Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)
            if not g.is_empty: gs.append(g)
    return unary_union(gs).buffer(0.3) if gs else Polygon()

MAPD = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map')

def map_drivable(key):

    from shapely.geometry import LineString, shape
    f = f'{MAPD}/{key}.json'
    if not os.path.exists(f): return Polygon()
    m = json.load(open(f)); gs = []
    for nm in ('drivable_area', 'carpark_area', 'ped_crossing'):
        r = (m.get('regions') or {}).get(nm)
        if not r: continue
        try: gs.append(shape(r).buffer(0.3))
        except Exception: pass
    for ln in (m.get('lines') or {}).get('lane') or []:
        try:
            P = np.asarray(ln.get('pts', ln) if isinstance(ln, dict) else ln, float)
            if P.ndim == 2 and len(P) >= 2: gs.append(LineString(P[:, :2]).buffer(2.2))
        except Exception: pass
    for ln in (m.get('lines') or {}).get('road_edge') or []:
        try:
            P = np.asarray(ln.get('pts', ln) if isinstance(ln, dict) else ln, float)
            if P.ndim == 2 and len(P) >= 2: gs.append(LineString(P[:, :2]).buffer(0.6))
        except Exception: pass
    return unary_union(gs).buffer(0) if gs else Polygon()

def overture_roads(key):

    from shapely.geometry import LineString
    f = f'{WGEO}/{key}.json'
    if not os.path.exists(f): return Polygon()
    gs = [LineString(np.asarray(r['xy'], float)).buffer(r['hw']) for r in json.load(open(f)).get('roads') or [] if r.get('hw') and len(r['xy']) >= 2]
    return unary_union(gs) if gs else Polygon()

def gt360_fp(key, buf=0.4):

    ds, clip = key.split('_', 1); f = f'{GT360}/{ds}/{clip}/objects_gt_360.json'
    if not os.path.exists(f): return Polygon(), 0
    out = []
    for o in json.load(open(f))['objects']:
        tr = o.get('track') or []
        if isinstance(tr, dict): tr = [tr]
        for b in tr[::3] if len(tr) > 30 else tr:
            try:
                p = dict(shape='box', c=np.asarray(b['center'], float), s=np.abs(np.asarray(b['size'], float)), R=np.asarray(b.get('R', np.eye(3)), float))
                out.append(G.footprint(p).buffer(buf))
            except Exception: pass
    return (unary_union(out) if out else Polygon()), len(out)

def ground_free(Ld, Xb, cell=1.0, nmin=3):

    import cv2
    if not Ld.ok or Ld.kg is None or len(Ld.Xg) < 10: return Polygon()
    X = Ld.Xg[:, :2]; lo = X.min(0) - 2; ij = ((X - lo) / cell).astype(int); n = ij.max(0) + 3
    g = np.zeros(n, np.int32); np.add.at(g, (ij[:, 0], ij[:, 1]), 1)
    if len(Xb):
        jb = ((Xb[:, :2] - lo) / cell).astype(int); ok = (jb >= 0).all(1) & (jb[:, 0] < n[0]) & (jb[:, 1] < n[1])
        b = np.zeros(n, np.int32); np.add.at(b, (jb[ok, 0], jb[ok, 1]), 1); g[b > 0] = 0
    M = (g >= nmin).astype(np.uint8); M = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); out = []
    for c in cs:
        if len(c) < 3: continue
        rc = c.reshape(-1, 2).astype(float)
        gg = Polygon(np.c_[lo[0] + (rc[:, 1] + 0.5) * cell, lo[1] + (rc[:, 0] + 0.5) * cell]).buffer(0)
        if not gg.is_empty and gg.area >= 6: out.append(gg)
    return unary_union(out).buffer(-0.5) if out else Polygon()

def detect_counts(S, key, pre=None, Xb=None):
    Ld, GR, SC, E = pre or BV.analyse(S, key)
    d = BV.detect(S, key, (Ld, GR, SC, E))

    if Xb is None: Xb = bld_points(key)
    miss = 0.0
    if len(Xb) and SC.path is not None:
        cell = np.floor(Xb[:, :2]).astype(int); u_, cnt = np.unique(cell, axis=0, return_counts=True)
        cc = u_[cnt >= 3] + 0.5
        if len(cc):
            near = shapely.distance(SC.path, shapely.points(cc)) <= 60.0; cc = cc[near]
            allf = unary_union([e['fp'] for e in E.values()]).buffer(1.0) if E else Polygon()
            inside = shapely.contains_xy(allf, cc[:, 0], cc[:, 1]) if not allf.is_empty else np.zeros(len(cc), bool)
            miss = float((~inside).sum())
    return dict(panel=d['n_sheet'], panel_open=d['C6_sheet'], disconnected=d['C6_gap'], interpenetrating=d['C6b_overlap'],
                floating=d['C6_float'], tilt=d['C6b_tilt'], yaw=d['C6b_yaw'], missing_m2=round(miss, 1), n_bld=d['n_bld'])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', default='')
    ap.add_argument('--key', required=True); ap.add_argument('--mode', default='foot'); ap.add_argument('--seen', type=int, default=0); ap.add_argument('--detect-only', action='store_true')
    a = ap.parse_args(); S = json.load(open(a.inp)); key = a.key
    pre = BV.analyse(S, key); Ld, GR, SC, E = pre; Xb = bld_points(key)
    if a.detect_only:
        print(json.dumps(dict(key=key, scene=a.inp, **detect_counts(S, key, pre, Xb)))); return
    os.makedirs(a.out, exist_ok=True)
    log = dict(module='m_bld_foot_ds', mode=a.mode, before=detect_counts(S, key, pre, Xb))
    fps, finfo = load_fps(SC, key); log['fp_info'] = {k: v for k, v in finfo.items() if k in ('source', 'src', 'accepted', 'mode', 'error', 'n', 'in1_after')}
    log['n_fp_raw'] = len(fps)
    path = SC.path
    kb = cKDTree(Xb[:, :2]) if len(Xb) > 10 else None

    cand = []
    for g, h in fps:
        if g.area < AMIN or path is None or g.distance(path) > ROI: continue
        if g.intersection(SC.road).area > ROADMAX * g.area: continue
        cand.append([g, h])
    log['n_fp_roi'] = len(cand)

    snaps = []
    for c in cand:
        g = c[0]; X = np.zeros((0, 2))
        if kb is not None:
            x0, y0, x1, y1 = g.bounds; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            idx = kb.query_ball_point([cx, cy], 0.5 * math.hypot(x1 - x0, y1 - y0) + BAND + SNAP_T)
            if idx:
                P = Xb[idx]; band = g.exterior.buffer(BAND)
                m = shapely.contains_xy(band, P[:, 0], P[:, 1])
                P = P[m]
                if len(P):
                    gz = np.array([Ld.ground_z(p[:2], r=4.0) or p[2] - 3 for p in P[:: max(1, len(P) // 200)]])
                    P = P[P[:, 2] >= np.median(gz) + 1.5]
                X = P[:, :2]
                if len(X) > 3000: X = X[np.random.default_rng(0).choice(len(X), 3000, replace=False)]
        if len(X) >= NMIN:
            dx, dy, rd, s0, s1 = snap(g, X); c.append(dict(dx=dx, dy=dy, rot=rd, s0=round(s0, 3), s1=round(s1, 3), n=len(X), mode='own'))
            snaps.append((dx, dy))
        else:
            c.append(dict(n=len(X), mode='none'))
    med = np.median(np.array(snaps), 0) if len(snaps) >= 3 else None
    for c in cand:
        sn = c[2]
        if sn['mode'] == 'none' and med is not None: sn.update(dx=float(med[0]), dy=float(med[1]), rot=0.0, mode='scene_median')
        if 'dx' in sn: c[0] = apply_snap(c[0], sn['dx'], sn['dy'], sn['rot'])

    keepE = {i for i, e in E.items() if e['wall_low']}
    veg_low = []
    for o in S['objects']:
        if any(t in BV.cat(o) for t in L7.VEG) and not G.is_flat_poly(o):
            for p in G.prims_of(o, static_only=False):
                try:
                    z0, z1 = G.prim_zrange(p); f = G.footprint(p).buffer(0)
                    gz = GR.z(*np.asarray(f.centroid.coords[0]))
                    if gz is None or z0 < gz + 2.0: veg_low.append(f)
                except Exception: pass
    veg_low = unary_union(veg_low) if veg_low else Polygon()
    env = unary_union([c[0] for c in cand]).buffer(10) if cand else Polygon()
    DRV = unary_union([drivable_reg(S), map_drivable(key), overture_roads(key)]); GTV, ngt = gt360_fp(key); log['n_gt360_boxes'] = ngt; log['map_drv_m2'] = round(DRV.area)
    parts = [DRV.intersection(env), GTV.intersection(env), SC.road.intersection(env), SC.camz.intersection(env), SC.camx.intersection(env), SC.dyn.intersection(env), SC.lroad.intersection(env), veg_low.intersection(env)]
    if SC._tree is not None and not env.is_empty:
        for j in SC._tree.query(env):
            i, gg = SC._items[int(j)]
            if i in E and i not in keepE: continue
            parts.append(gg)
    forb = unary_union([p for p in parts if not p.is_empty]).buffer(0) if parts else Polygon()

    cand.sort(key=lambda c: -c[0].area)
    free = ground_free(Ld, Xb) if a.mode != 'nocarve' else Polygon()
    taken = Polygon(); new = []; items = []
    for ci, c in enumerate(cand):
        g, hov, sn = c
        if a.seen and sn.get('mode') != 'own' and g.distance(path) > 30.0: continue
        a0 = g.area
        g = g.difference(taken.buffer(0.05)).difference(free).buffer(-0.3, join_style=2).buffer(0.3, join_style=2)
        if g.is_empty or g.area < RMIN_A: continue
        pieces = sorted([p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and p.area >= RMIN_A], key=lambda p: -p.area)
        if sum(p.area for p in pieces) < 0.25 * a0 and a0 > 200: continue
        for pi, g in enumerate(pieces[:4]):
            u, n = obb_frame(g)
            boxes = []
            for ur, nr in rects_of(g, u, n):
                r = shrink(u, n, ur, nr, forb)
                if r is None: continue
                ur, nr = r
                if ur[1] - ur[0] < RMIN_W or nr[1] - nr[0] < RMIN_W or (ur[1] - ur[0]) * (nr[1] - nr[0]) < RMIN_A: continue
                R = L7.rect(u, n, ur, nr)
                if R.intersection(taken).area > 0.5: continue
                boxes.append([ur, nr, R])
            if not boxes: continue
            FP = unary_union([b[2] for b in boxes])
            z0 = BV.base_z(GR, Ld, FP.convex_hull, None)
            if z0 is None: continue

            hsrc, conf, top = None, None, None
            if kb is not None:
                x0, y0, x1, y1 = FP.bounds
                idx = kb.query_ball_point([(x0 + x1) / 2, (y0 + y1) / 2], 0.5 * math.hypot(x1 - x0, y1 - y0) + 1.0)
                P = Xb[idx] if idx else np.zeros((0, 3))
                if len(P): P = P[shapely.contains_xy(FP.buffer(1.0), P[:, 0], P[:, 1])]
                if len(P) >= 30 and np.percentile(P[:, 2], 95) - z0 >= 2.5:
                    top = float(np.percentile(P[:, 2], 95)); hsrc, conf = f'lidar_p95(n={len(P)})', 'high'
            if top is None and hov:
                top = z0 + float(hov); hsrc, conf = 'overture_height', 'med'
            if top is None:
                tops = [E[i]['z1'] for i in E if i not in keepE and E[i]['fp'].intersection(FP).area >= 0.3 * min(FP.area, max(E[i]['fp'].area, 1e-6))]
                if tops: top = float(max(tops)); hsrc, conf = 'ds_overlap_top', 'med'
            if top is None:
                top = z0 + STOREY * DEF_FL; hsrc, conf = f'default_{DEF_FL}x{STOREY}m', 'low'
            top = max(top, z0 + 3.0)
            boxes = [b for b in boxes if min(b[0][1] - b[0][0], b[1][1] - b[1][0]) >= max(RMIN_W, (top - z0) / 2.5)]
            if not boxes: continue
            FP = unary_union([b[2] for b in boxes])
            oid = f'bldfoot_{ci:03d}_{pi}'
            v = BV.block_entity(oid, [(u, b[0], b[1], z0, top) for b in boxes], 'map footprint',
                                dict(footprint=finfo.get('source'), snap=sn, height_src=hsrc, conf=conf, n_rect=len(boxes)))
            v['provenance']['src'] = f"m_bld_foot_ds {finfo.get('source')} footprint (public map), LiDAR-snapped"
            taken = unary_union([taken, FP]); new.append((v, FP))
            items.append(dict(id=oid, area=round(FP.area, 1), h=round(top - z0, 1), hsrc=hsrc, conf=conf, snap=sn, n_rect=len(boxes)))
    log['blocks'] = items; log['n_blocks'] = len(new)

    NB = unary_union([fp for _, fp in new]) if new else Polygon()
    drop = set(); kept_fix = []
    for i, e in E.items():
        if i in keepE: continue
        if a.mode == 'footall':
            if path is not None and e['fp'].distance(path) <= ROI + 10: drop.add(i)
            continue
        cov = e['fp'].intersection(NB.buffer(1.5)).area / max(e['fp'].area, 1e-6)
        if cov >= 0.30 or (e['sheet'] and e['fp'].distance(NB) <= 8.0): drop.add(i)

    crowns = []
    for o in S['objects']:
        if re.search(r'(?<!s)tree|vegetation|palm|shrub|bush|hedge', BV.cat(o), re.I) and not G.is_flat_poly(o):
            try: crowns.append(unary_union([G.footprint(p).buffer(0) for p in G.prims_of(o, static_only=False)]).buffer(1.0))
            except Exception: pass
    CR = unary_union(crowns) if crowns else Polygon()
    kept_tree = []
    for _ in range(3):
        REM = unary_union([NB] + [E[j]['fp'] for j in E if j not in drop])
        HU = unary_union([g.convex_hull for g in getattr(REM.buffer(0.05), 'geoms', [REM.buffer(0.05)])]) if not REM.is_empty else Polygon()
        ch = False
        for i in sorted(drop):
            lost = E[i]['fp'].difference(REM).intersection(CR).intersection(HU)
            if lost.area >= 2.0: drop.discard(i); kept_tree.append(E[i]['id']); ch = True
        if not ch: break
    log['kept_for_tree_carve'] = kept_tree

    for j, o in enumerate(S['objects']):
        if j in E or G.is_flat_poly(o) or str(o.get('kind', '')).lower() in ('dynamic', 'human') or any(t in BV.cat(o) for t in L7.VEG): continue
        ps = G.prims_of(o, static_only=False)
        if not ps: continue
        try:
            fo = unary_union([G.footprint(p).buffer(0) for p in ps]); zo = min(G.prim_zrange(p)[0] for p in ps)
        except Exception: continue
        gz = GR.z(*np.asarray(fo.centroid.coords[0]))
        if gz is None or zo < gz + 0.5: continue
        host = [i for i in drop if E[i]['fp'].distance(fo) <= 0.1]
        if host and fo.distance(NB) > 0.3:
            for i in host: drop.discard(i)
            kept_fix.append(dict(fixture=str(o.get('id')), hosts=[E[i]['id'] for i in host]))
    log['kept_for_fixture'] = kept_fix
    objs = [o for i, o in enumerate(S['objects']) if i not in drop] + [v for v, _ in new]
    S2 = dict(S, objects=objs); S2['bld_foot_v27'] = dict(n_new=len(new), n_dropped=len(drop), mode=a.mode, source=finfo.get('source'))
    log['n_dropped'] = len(drop); log['dropped'] = [E[i]['id'] for i in sorted(drop)][:200]
    log['after'] = detect_counts(S2, key, None, Xb) if new or drop else log['before']
    json.dump(S2, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/foot_log.json', 'w'), indent=1, default=str)
    print(json.dumps(dict(key=key, mode=a.mode, n_fp_roi=log['n_fp_roi'], n_new=len(new), n_dropped=len(drop), before=log['before'], after=log['after'])))

if __name__ == '__main__':
    main()
