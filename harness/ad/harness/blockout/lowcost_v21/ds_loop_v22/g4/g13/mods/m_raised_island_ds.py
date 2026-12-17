

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _g13_sys, os as _g13_os
for _p in ((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'), (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g13/mods')):
    if _p not in _g13_sys.path:
        _g13_sys.path.insert(1, _p)

import argparse, json, math, os, sys, time
import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Polygon, MultiPoint, Point, shape, LineString
from shapely.ops import unary_union
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m_ground_rebuild_ds as G1
W = G1.W
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/object_tmpl'))
import obj_templates as OT

R = (__import__("os").environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2')
MAPD = G1.MAPD; GR2 = G1.GR2; STG = G1.STG
D77A = None
ROI_BUF = 80.0; AMIN = 3.0; AMAX = 600.0; B_ADJ = 0.6
STEP_DS = 1.0; OFF = 0.9; R_DISC = 0.7; NDISC = 3
COV_MIN = 0.25; PLANTER_DEN = 1.0; PAINT_VEG = 0.6; PLANTER_COV = 0.15; PLANTER_N = 100; STEP_DEF = 0.15; VIS_D = 40.0; VERGE_D = 5.0; STEP_MIN = 0.06; FRAC_MIN = 0.6; STEP_VEG = 0.04; VEG_DEN = 0.5; PAINT_DZ = 0.05
STEP_LO = 0.08; RAISED_DZ = 0.05; STEP_HI = 0.30
CURB_W = 0.2; SOIL = 0.02; SLIVER = 0.5; EPS = 2e-3
VEG_LO = 0.15; VEG_HI = 2.2; SHRUB_RES = 0.5; SHRUB_BLOCK = 3.0; SHRUB_MINC = 4; SHRUB_HMIN = 0.4; SHRUB_HMAX = 2.0; SHRUB_SINK = 0.05
CELL = 4.0
HATCH = [False]
CLIP_CATS = set(W.GROUND_CATS) | {"curb", "crosswalk", "ped_crossing", "marking", "lane_marking"}
D77C = {'terrain', 'grass', 'ground', 'sidewalk', 'walkway', 'path', 'other_ground'}
VEG_CATS = {'tree', 'palm tree', 'palm', 'shrub', 'bush', 'hedge', 'vegetation', 'plant'}

def poly3(o):
    p = o.get('poly')
    return np.asarray(json.loads(p) if isinstance(p, str) else p, float)

def polys(g, amin=0.0):
    return G1.polys(g, amin)

def load_map(key):
    gt = json.load(open(f'{MAPD}/{key}.json')); reg = gt.get('regions', {}); src = 'official'
    if not reg.get('drivable_area') and os.path.exists(f'{GR2}/{key}.json'):
        reg = json.load(open(f'{GR2}/{key}.json')).get('regions', {}); src = 'gr2'
    mask = None
    if src == 'gr2' and D77A is not None:
        rec = json.load(open(D77A)).get(key)
        if rec:
            try:
                mask = shape(json.load(open(json.load(open(rec['validation_path']))['mask_path']))['regions']['drivable_area']).buffer(0)
            except Exception:
                mask = None
    return reg, src, mask

LG_LAB = None

def lidar(key):
    global LG_LAB
    Xg, labg, _ = G1.lidar_ground(key)
    gm = np.isin(labg, ['road', 'sidewalk', 'terrain', 'parking', 'other_ground', 'ground', 'curb', 'lane_marking', 'crosswalk'])
    LG_LAB = np.asarray(labg[gm])
    d = np.load(f'{STG}/{key}/materials/points_static_sem.npz'); cls = [str(c) for c in d['seg_classes']]
    vid = [i for i, c in enumerate(cls) if c == 'vegetation']
    V = d['xyz'][np.isin(d['sem'], vid)].astype(float)
    return Xg[gm], V

def candidates(reg, roi):
    street = unary_union([shape(reg[k]).buffer(0) for k in ('drivable_area', 'ped_crossing', 'carpark_area', 'driveway') if reg.get(k)])
    out = []
    for p in polys(street):
        for r in p.interiors:
            h = Polygon(r).buffer(0)
            if AMIN <= h.area <= AMAX and h.intersects(roi):
                out.append(('hole', h))
    wk = shape(reg['walkway']).buffer(0) if reg.get('walkway') else Polygon()
    mroi = roi.buffer(0)
    free = mroi.difference(street.buffer(0.05)).difference(wk.buffer(0.05))
    holes = unary_union([h for _, h in out]) if out else Polygon()
    st_b = street.buffer(0.6)
    for c in polys(free):
        if not (AMIN <= c.area <= AMAX) or c.buffer(-0.01).intersects(holes):
            continue
        ring = c.exterior
        clip_part = ring.intersection(mroi.exterior.buffer(0.3))
        L = ring.length - (clip_part.length if not clip_part.is_empty else 0)
        if L <= 1:
            continue
        adj = ring.intersection(st_b).length - (clip_part.intersection(st_b).length if not clip_part.is_empty else 0)
        if adj / L >= B_ADJ:
            out.append(('enclosed', c.buffer(0.05).buffer(-0.05) if c.buffer(0.05).buffer(-0.05).area > 0.5 * c.area else c))

    if not wk.is_empty:
        taken = unary_union([h for _, h in out]) if out else Polygon()
        sand = free.intersection(street.buffer(VERGE_D)).intersection(wk.buffer(VERGE_D)).difference(taken.buffer(0.05))
        sand = sand.buffer(-0.3).buffer(0.3)
        for c in polys(sand):
            if AMIN <= c.area <= AMAX and c.exterior.intersection(st_b).length >= 0.3 * c.exterior.length:
                out.append(('verge', c))
    return out, street

def ring_samples(h, ds=STEP_DS):
    b = h.exterior; L = b.length; n = max(int(L / ds), 8)
    P, N = [], []
    for t in np.linspace(0, L, n, endpoint=False):
        p = np.array(b.interpolate(t).coords[0]); q = np.array(b.interpolate((t + 0.25) % L).coords[0])
        tg = (q - p) / max(np.linalg.norm(q - p), 1e-9); nrm = np.array([-tg[1], tg[0]])
        if not h.contains(Point(*(p + 0.3 * nrm))):
            nrm = -nrm
        P.append(p); N.append(nrm)
    return np.array(P), np.array(N)

def measure(h, XG, kd, V, kdv, street=None, campath=None):

    P, N = ring_samples(h)
    if street is not None:
        on = shapely.contains_xy(street.buffer(0.3), *(P - OFF * N).T)
        P, N = P[on], N[on]
    if campath is not None and len(P):
        on = np.asarray(shapely.distance(shapely.points(P), campath)) <= VIS_D
        P, N = P[on], N[on]
    dz = []; nmeas = 0; PO, ZO = [], []; labs = []
    for p, nrm in zip(P, N):
        ii = kd.query_ball_point(p + OFF * nrm, R_DISC); oo = kd.query_ball_point(p - OFF * nrm, R_DISC)
        if len(oo) >= NDISC:
            zo = np.percentile(XG[oo, 2], 30); PO.append(p); ZO.append(zo)
            if len(ii) >= NDISC:
                zi = np.percentile(XG[ii, 2], 30); dz.append(zi - zo); nmeas += 1
    dz = np.array(dz)
    step = float(np.median(dz)) if len(dz) else float('nan')
    frac = float(np.mean(dz > 0.04)) if len(dz) else 0.0
    cov = nmeas / max(len(P), 1); cov_out = len(PO) / max(len(P), 1)
    if LG_LAB is not None:
        x0, y0, x1, y1 = h.bounds
        sel = kd.query_ball_point([(x0 + x1) / 2, (y0 + y1) / 2], math.hypot(x1 - x0, y1 - y0) / 2 + 0.1)
        sel = [i for i in sel if h.buffer(-0.3).contains(Point(XG[i, 0], XG[i, 1]))] if sel else []
        labs = list(LG_LAB[sel]) if sel else []
    lowv = np.zeros((0, 3))
    if len(V) and len(PO) >= 3:
        x0, y0, x1, y1 = h.bounds
        idx = kdv.query_ball_point([(x0 + x1) / 2, (y0 + y1) / 2], math.hypot(x1 - x0, y1 - y0) / 2 + 0.1)
        if idx:
            hin = h.buffer(-0.2) if h.buffer(-0.2).area > 0 else h
            C = V[idx]; C = C[shapely.contains_xy(hin, C[:, 0], C[:, 1])]
            if len(C):
                PO = np.array(PO); ZO = np.array(ZO); k = min(6, len(PO))
                d, j = cKDTree(PO).query(C[:, :2], k=k); w = 1.0 / np.maximum(d, 0.2) ** 2
                zbase = (w * ZO[j]).sum(1) / w.sum(1) + (step if np.isfinite(step) else 0)
                hh = C[:, 2] - zbase
                lowv = C[(hh > VEG_LO) & (hh < VEG_HI)]
    den = len(lowv) / max(h.area, 1.0)
    nsw = sum(1 for l in labs if l == 'sidewalk'); nter = sum(1 for l in labs if l in ('terrain', 'ground', 'other_ground'))
    return dict(step=step, frac=frac, cov=cov, cov_out=cov_out, nmeas=nmeas, nsamp=len(P), veg_low=len(lowv), veg_den=den,
                lab_sidewalk=nsw, lab_terrain=nter), lowv

def decide(m, kind):
    if m['cov'] < COV_MIN or m['nmeas'] < 6:

        if m['cov_out'] >= PLANTER_COV and m['veg_den'] >= PLANTER_DEN and m['veg_low'] >= PLANTER_N:
            return 'island_planter'
        return 'undecided_low_coverage'
    if kind == 'verge' and m['veg_den'] < VEG_DEN:
        return 'verge_no_planting'
    if m['step'] >= STEP_MIN and m['frac'] >= FRAC_MIN:
        return 'island'
    if m['step'] >= STEP_VEG and m['veg_den'] >= (PLANTER_DEN if kind == 'hole' else VEG_DEN):
        return 'island'
    if m['step'] < PAINT_DZ and m['veg_den'] < PAINT_VEG:
        return 'paint'
    return 'undecided'

def obj_footprints(objs):

    out = []
    for o in objs:
        if o.get('kind') == 'stuff':
            continue
        for b in (o.get('boxes') or [])[:400]:
            c = b.get('center'); sz = b.get('size')
            if c is None or sz is None:
                continue
            out.append((c[0], c[1], 0.5 * math.hypot(sz[0], sz[1]), str(o.get('category', '')).lower(), o.get('kind'), c[2] - sz[2] / 2, c[2] + sz[2] / 2, o.get('id')))
    return out

def _gr4_main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--detect_only', action='store_true')
    ap.add_argument('--exclude', default='', help='x:y,x:y island centroids not to build (self-check rounds)')
    a, _unk = ap.parse_known_args(argv); t0 = time.time()
    EXCL = [tuple(map(float, e.split(':'))) for e in a.exclude.split(',') if e]
    KINDS = [x for x in os.environ.get('GR4_KINDS', '').split(',') if x]
    s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)
    log = dict(key=a.key, module='m_raised_island', input=os.path.realpath(a.inp), acceptance='absolute ground checks, non-ground not worse')
    reg, src, mask = load_map(a.key); log['map'] = src
    if not reg.get('drivable_area'):
        log['status'] = 'skipped: no drivable polygon'; log['islands'] = 0
        if not a.detect_only:
            json.dump(s, open(f'{a.out}/scene.json', 'w'))
        json.dump(log, open(f'{a.out}/m_raised_island_log.json', 'w'), indent=1); print(json.dumps(log)); return
    cam = np.array([[f['c2w'][0][3], f['c2w'][1][3]] for f in s['frames']])
    roi = MultiPoint(cam).convex_hull.buffer(ROI_BUF, quad_segs=32)
    inner = roi.buffer(-2.0)
    XG, V = lidar(a.key)
    kd = cKDTree(XG[:, :2]); kdv = cKDTree(V[:, :2]) if len(V) else None
    cands, street = candidates(reg, roi)
    campath = LineString(cam) if len(cam) > 1 else Point(cam[0])
    blds = G1.building_footprints(s['objects'])
    bldu = unary_union(blds).buffer(0.3) if blds else Polygon()
    rows = []; islands = []; paints = []
    for kind, h in cands:
        h0 = h
        h = h.intersection(inner)
        h = max(polys(h), key=lambda p: p.area) if not h.is_empty and polys(h) else Polygon()
        if h.is_empty or h.area < AMIN:
            continue
        m, lowv = measure(h, XG, kd, V, kdv, street if kind != 'hole' else None, campath)
        dec = decide(m, kind)
        row = dict(kind=kind, area=round(h.area, 1), at=[round(h.centroid.x, 1), round(h.centroid.y, 1)],
                   dcam=round(float(np.min(np.hypot(cam[:, 0] - h.centroid.x, cam[:, 1] - h.centroid.y))), 1),
                   **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, decision=dec)
        if dec in ('island', 'island_planter') and KINDS and kind not in KINDS:
            row['decision'] = dec = 'island_fallback_kind_off'
        if dec == 'island_planter' and KINDS and 'planter' not in KINDS:
            row['decision'] = dec = 'island_fallback_kind_off'
        if dec in ('island', 'island_planter') and any(math.hypot(h.centroid.x - ex, h.centroid.y - ey) < 1.0 for ex, ey in EXCL):
            row['decision'] = dec = 'island_selfcheck_conflict'
        if dec in ('island', 'island_planter'):
            hb = h
            if mask is not None:
                hb = h.difference(mask.buffer(0.05))
                hb = max(polys(hb), key=lambda p: p.area) if polys(hb) else Polygon()
                if hb.area < 0.5 * h.area:
                    row['decision'] = dec = 'island_in_d77_mask'; rows.append(row); continue
            if not bldu.is_empty:
                hb = hb.difference(bldu); hb = max(polys(hb), key=lambda p: p.area) if polys(hb) else Polygon()
            hb = hb.simplify(0.05).difference(street.buffer(0.01))
            hb = max(polys(hb), key=lambda p: p.area) if polys(hb) else Polygon()
            if mask is not None and not hb.is_empty:
                hb = hb.difference(mask.buffer(0.01)); hb = max(polys(hb), key=lambda p: p.area) if polys(hb) else Polygon()
            if hb.is_empty or hb.area < AMIN or hb.buffer(-CURB_W).area < 0.5:
                row['decision'] = 'island_too_thin'; rows.append(row); continue
            islands.append((hb, m, lowv, row))
        if dec == 'paint' and kind == 'hole' and HATCH[0]:
            hb = h.simplify(0.05)
            if not bldu.is_empty:
                hb = hb.difference(bldu)
            hb = max(polys(hb), key=lambda p: p.area) if polys(hb) else Polygon()
            if not hb.is_empty and hb.area >= AMIN and not any(math.hypot(h.centroid.x - ex, h.centroid.y - ey) < 1.0 for ex, ey in EXCL):
                paints.append((hb, row))
            elif not hb.is_empty:
                row['decision'] = 'paint_selfcheck_conflict' if any(math.hypot(h.centroid.x - ex, h.centroid.y - ey) < 1.0 for ex, ey in EXCL) else row['decision']
        rows.append(row)
    log['candidates'] = rows
    log['islands'] = len(islands)
    log['counts'] = {d: sum(1 for r in rows if r['decision'] == d) for d in sorted(set(r['decision'] for r in rows))}
    if a.detect_only:
        log['secs'] = round(time.time() - t0, 1)
        json.dump(log, open(f'{a.out}/m_raised_island_log.json', 'w'), indent=1); print(json.dumps(dict(key=a.key, islands=len(islands), counts=log['counts']))); return

    objs = s['objects']
    gcaps = [o for o in objs if o.get('kind') == 'stuff' and o.get('poly') and str(o.get('category', '')).lower() in CLIP_CATS and not o.get('height')]
    road_caps = [o for o in gcaps if str(o.get('category', '')).lower() in ('road', 'drivable_area', 'lane', 'parking', 'carpark')]
    top_road = W.top_sampler(road_caps, res=0.25) if road_caps else None
    top_all = W.top_sampler([o for o in gcaps if str(o.get('category', '')).lower() in W.GROUND_CATS], res=0.25)
    new = []; cnt = {}
    def emit(cat, rings, note, group=None, thick=None):
        for r in rings:
            n = cnt.get(cat, 0); cnt[cat] = n + 1
            o = dict(id=f"gr4_{cat}_{n:05d}", category=cat, kind='stuff', poly=r, thickness=thick or G1.THICK.get(cat, 0.3),
                     provenance=dict(module='m_raised_island', note=note))
            if group:
                o['surface_group'] = group
            new.append(o)
    others = obj_footprints(objs)
    import m_ground_z as MZ
    lg = MZ.LG(a.key); accepted = []
    shrubs = []; fixlog = []
    meas = [mm['step'] for _, mm, _, rr in islands if rr['decision'] == 'island' and np.isfinite(mm['step'])]
    step_scene = float(np.clip(np.median(meas), STEP_LO, STEP_HI)) if meas else STEP_DEF
    for k, (h, m, lowv, row) in enumerate(islands):
        measured = row['decision'] == 'island' and np.isfinite(m['step'])
        step = float(np.clip(m['step'], STEP_LO, STEP_HI)) if measured else step_scene
        row['step_src'] = 'lidar_boundary' if measured else ('scene_islands_median' if meas else 'default')
        topcat = 'sidewalk' if (m['veg_low'] == 0 and m['lab_sidewalk'] > 2 * max(m['lab_terrain'], 1)) else 'terrain'

        P, N = ring_samples(h, 0.5)
        Q = P - 0.35 * N
        zr = np.asarray(top_road(Q), float) if top_road is not None else np.full(len(Q), np.nan)
        onst = shapely.contains_xy(street.buffer(0.5), Q[:, 0], Q[:, 1])
        ok = np.isfinite(zr) & onst
        if ok.sum() < 3:
            za = np.asarray(top_all(Q), float); zr = np.where(np.isfinite(zr), zr, za); ok = np.isfinite(zr) & onst
        if ok.sum() < 3:
            row['decision'] = 'island_no_road_edge'; continue
        BP, BZ = P[ok], zr[ok]

        A_ = np.c_[BP, np.ones(len(BP))]; cpl, *_ = np.linalg.lstsq(A_, BZ, rcond=None)
        res = BZ - A_ @ cpl; row['plane_res_max'] = round(float(np.abs(res).max()), 3); row['plane_res_rms'] = round(float(np.sqrt((res ** 2).mean())), 3)
        kdb = cKDTree(BP)
        plane = lambda xy, cpl=cpl: np.atleast_2d(np.asarray(xy, float)) @ cpl[:2] + cpl[2]
        def zedge(xy, BP=BP, BZ=BZ, kdb=kdb):
            xy = np.atleast_2d(np.asarray(xy, float)); kk = min(8, len(BP))
            d, j = kdb.query(xy, k=kk); d = np.maximum(d, 0.05); w = 1.0 / d ** 2
            return (w * BZ[j]).sum(1) / w.sum(1)
        fcurb = lambda xy, step=step, zedge=zedge, plane=plane: np.maximum(plane(xy), zedge(xy)) + step
        fsoil = lambda xy, step=step, plane=plane: plane(xy) + step - SOIL
        top = h.buffer(-CURB_W, join_style='mitre')
        ring = h.buffer(EPS, join_style='mitre').difference(top)
        grp = f'gr4_island{k:03d}'
        r_curb = G1.tile(ring, fcurb, cell=8.0); r_top = G1.tile(h, fsoil, cell=CELL)

        Vt = np.array([v for r in r_curb + r_top for v in r], float)
        zl, tol = lg.z(Vt[:, :2], Vt[:, 2])
        nb = int((np.isfinite(zl) & (np.abs(Vt[:, 2] - zl) > 0.9 * tol)).sum())
        if nb:
            row['decision'] = 'island_lidar_conflict'; row['lidar_bad_vertices'] = nb; continue
        emit('curb', r_curb, f'raised island curb ring {CURB_W} m, top = road edge + step {step:.2f} m', group=grp)
        emit(topcat, r_top, f'raised island top ({topcat}), road edge + step {step:.2f} m (LiDAR boundary step)', group=grp + '_top')
        accepted.append((h, fsoil))

        ns = 0; why = {}
        if len(lowv) >= SHRUB_MINC:
            zt = fsoil(lowv[:, :2]); hh = lowv[:, 2] - zt
            L_ = lowv[(hh > VEG_LO) & (hh < VEG_HI)]; hh = hh[(hh > VEG_LO) & (hh < VEG_HI)]
            inner_top = top.buffer(-0.15)
            if len(L_) >= SHRUB_MINC and not inner_top.is_empty:
                bx = np.floor(L_[:, 0] / SHRUB_BLOCK).astype(int); by = np.floor(L_[:, 1] / SHRUB_BLOCK).astype(int)
                for key_ in sorted(set(zip(bx, by))):
                    sel = (bx == key_[0]) & (by == key_[1])
                    if sel.sum() < SHRUB_MINC:
                        why['few'] = why.get('few', 0) + 1; continue
                    C = L_[sel]; hs = hh[sel]
                    occ = {(int(math.floor(x / SHRUB_RES)), int(math.floor(y / SHRUB_RES))) for x, y in C[:, :2]}
                    if len(occ) < SHRUB_MINC:
                        continue
                    cx, cy = np.median(C[:, 0]), np.median(C[:, 1])
                    ex = np.percentile(C[:, 0], 95) - np.percentile(C[:, 0], 5) + SHRUB_RES
                    ey = np.percentile(C[:, 1], 95) - np.percentile(C[:, 1], 5) + SHRUB_RES
                    Lx, Ly = float(np.clip(ex, 0.8, SHRUB_BLOCK)), float(np.clip(ey, 0.8, SHRUB_BLOCK))
                    H = float(np.clip(np.percentile(hs, 85), SHRUB_HMIN, SHRUB_HMAX))

                    fit = False
                    for sc in (1.0, 0.8, 0.65, 0.5):
                        e = Point(cx, cy).buffer(1.0, quad_segs=8)
                        e = shapely.affinity.scale(e, Lx * sc / 2, Ly * sc / 2)
                        if inner_top.contains(e):
                            fit = True; Lx, Ly = Lx * sc, Ly * sc; break
                    if not fit:
                        core = inner_top.buffer(-0.35)
                        if core.is_empty:
                            why['nofit'] = why.get('nofit', 0) + 1; continue
                        p_ = Point(cx, cy)
                        if not core.contains(p_):
                            from shapely.ops import nearest_points
                            q_ = nearest_points(core, p_)[0]
                            if q_.distance(p_) > 1.5:
                                why['nofit'] = why.get('nofit', 0) + 1; continue
                            cx, cy = q_.x, q_.y; p_ = q_
                        d_ = inner_top.boundary.distance(p_)
                        Lx = Ly = float(min(2 * d_ * 0.95, max(Lx, Ly)))
                        if Lx < 0.7:
                            why['nofit'] = why.get('nofit', 0) + 1; continue
                    rr = 0.5 * max(Lx, Ly)
                    clash = False
                    for (ox, oy, orad, ocat, okind, zmin, zmax, oid) in others + [(x_[0], x_[1], x_[2], 'shrub', 'static', 0, 0, '') for x_ in shrubs]:
                        dd = math.hypot(ox - cx, oy - cy)
                        if ocat in VEG_CATS:
                            if dd < 0.6 * (orad + rr) and zmin < float(fsoil([[cx, cy]])[0]) + VEG_HI + 0.5:
                                clash = True; break
                        elif dd < orad * 0.8 + rr:
                            clash = True; break
                    if clash:
                        why['clash'] = why.get('clash', 0) + 1; continue
                    z0 = float(fsoil([[cx, cy]])[0]) - SHRUB_SINK
                    oid = f'gr4_shrub_{a.key[-6:]}_{k:03d}_{ns:02d}'.replace('-', '_')
                    parts = OT.tree_parts('shrub', dict(H=H + SHRUB_SINK, zb=0.0, L=Lx, W=Ly, d=0.1), oid)
                    for p_ in parts:
                        p_['center'] = [p_['center'][0] + cx, p_['center'][1] + cy, p_['center'][2] + z0]
                    ob = dict(id=oid, category='shrub', kind='static',
                              boxes=[dict(frame=-1, center=[float(cx), float(cy), z0 + (H + SHRUB_SINK) / 2], size=[Lx, Ly, H + SHRUB_SINK], R=np.eye(3).tolist())],
                              provenance='m_raised_island: low vegetation LiDAR returns on a raised island; tree.shrub template',
                              parts=parts, obj_tmpl=dict(version='m_raised_island_v26', family='tree',
                                                         items=[dict(item=oid, template='tree.shrub', how='lidar_low_veg_on_island', confidence=0.8)]))
                    new.append(ob); shrubs.append((cx, cy, rr)); ns += 1
        row.update(step_used=round(step, 3), shrubs=ns, shrub_skip=why, n_lowveg=int(len(lowv)), built_area=round(h.area, 1), top=topcat, centroid=[round(h.centroid.x, 3), round(h.centroid.y, 3)])
        fixlog.append(row)

    repaved = []; paint_planes = []
    for h, row in paints:
        P, N = ring_samples(h, 0.5); Q = P - 0.35 * N
        zr = np.asarray(top_road(Q), float) if top_road is not None else np.full(len(Q), np.nan)
        ok = np.isfinite(zr) & shapely.contains_xy(street.buffer(0.5), Q[:, 0], Q[:, 1])
        if ok.sum() < 6:
            row['decision'] = 'paint_no_road_edge'; continue
        A_ = np.c_[P[ok], np.ones(int(ok.sum()))]; cpl, *_ = np.linalg.lstsq(A_, zr[ok], rcond=None)
        plane = lambda xy, cpl=cpl: np.atleast_2d(np.asarray(xy, float)) @ cpl[:2] + cpl[2]
        x0, y0, x1, y1 = h.bounds
        gx_, gy_ = np.meshgrid(np.arange(x0, x1, 0.5), np.arange(y0, y1, 0.5)); xy = np.c_[gx_.ravel(), gy_.ravel()]
        xy = xy[shapely.contains_xy(h.buffer(-0.3), xy[:, 0], xy[:, 1])]
        if len(xy) < 4:
            continue
        nonroad = [o for o in objs if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height')
                   and str(o.get('category', '')).lower() in (W.GROUND_CATS - {'road', 'drivable_area', 'lane', 'parking', 'carpark'})]
        tn = W.top_sampler(nonroad, res=0.25) if nonroad else None
        zt = np.asarray(tn(xy), float) if tn is not None else np.full(len(xy), np.nan)
        cover = float(np.isfinite(zt).mean()); rise = float(np.nanmedian(zt - plane(xy))) if np.isfinite(zt).any() else float('nan')
        row.update(nonroad_cover=round(cover, 2), nonroad_rise=round(rise, 3) if np.isfinite(rise) else None)
        if not (cover >= 0.3 and np.isfinite(rise) and rise > RAISED_DZ):
            row['decision'] = 'paint_already_flush'; continue
        r_road = G1.tile(h.buffer(EPS, join_style='mitre'), plane, cell=CELL)
        Vt = np.array([v for r in r_road for v in r], float)
        zl, tol = lg.z(Vt[:, :2], Vt[:, 2])
        if int((np.isfinite(zl) & (np.abs(Vt[:, 2] - zl) > 0.9 * tol)).sum()):
            row['decision'] = 'paint_lidar_conflict'; continue
        emit('road', r_road, 'painted hatch hole of the map drivable (flush by LiDAR, no planting): re-paved as road at the road-edge plane')
        row['decision'] = 'paint_repaved'; row['centroid'] = [round(h.centroid.x, 3), round(h.centroid.y, 3)]
        accepted.append((h, lambda xy: np.full(len(np.atleast_2d(xy)), -1e9)))
        paint_planes.append((h, plane)); repaved.append(row)

    keep = list(objs); n_drop = n_cut = n_under = 0
    if accepted:
        IU = unary_union([h for h, _ in accepted]); shapely.prepare(IU)
        ISL_U = unary_union([h for h, _ in accepted if not any(h is p_ for p_, _r in paints)]) if len(accepted) > len(repaved) else Polygon()
        STREETC = {"road", "sidewalk", "curb", "parking", "carpark", "lane", "drivable_area", "crosswalk", "ped_crossing", "walkway", "path"}
        keep = []
        for o in objs:
            cat = str(o.get('category', '')).lower()
            if not (o.get('kind') == 'stuff' and o.get('poly') and cat in CLIP_CATS and not o.get('height')) or str(o.get('id', '')).startswith('gr4_'):
                keep.append(o); continue
            P = poly3(o)
            if P.ndim != 2 or len(P) < 3:
                keep.append(o); continue
            g = Polygon(P[:, :2]).buffer(0)
            if not g.intersects(IU):
                keep.append(o); continue
            if cat in ('crosswalk', 'ped_crossing', 'marking', 'lane_marking') and (ISL_U.is_empty or g.intersection(ISL_U).area < 1e-4):
                keep.append(o); continue
            ov = g.intersection(IU)
            if ov.area < 1e-4:
                keep.append(o); continue
            if cat not in STREETC:
                if cat in ('marking', 'lane_marking'):
                    n_under += 1; keep.append(o); continue
                x0, y0, x1, y1 = ov.bounds
                gx_, gy_ = np.meshgrid(np.arange(x0, x1 + 0.25, 0.25), np.arange(y0, y1 + 0.25, 0.25))
                xy = np.c_[gx_.ravel(), gy_.ravel()]; xy = xy[shapely.contains_xy(ov.buffer(0.05), xy[:, 0], xy[:, 1])]
                xy = np.vstack([xy, P[:, :2][shapely.contains_xy(IU.buffer(0.05), P[:, 0], P[:, 1])]]) if len(xy) else P[:, :2]
                zo = G1.zfun_orig(P)(xy)
                zi = np.full(len(xy), np.inf)
                for hh_, fs_ in accepted:
                    mm_ = shapely.contains_xy(hh_.buffer(0.1), xy[:, 0], xy[:, 1])
                    if mm_.any():
                        zi[mm_] = np.minimum(zi[mm_], fs_(xy[mm_]))
                if np.all(~np.isfinite(zi) | (zo < zi - 0.03)):
                    n_under += 1; keep.append(o); continue
            rest = g.difference(IU.buffer(EPS, join_style='mitre'))
            if rest.area < 1e-3:
                n_drop += 1; continue
            if cat in D77C:
                parts_ = sorted(polys(rest.buffer(-1e-3), 0.01), key=lambda p: -p.area)
                parts_ = parts_[:1] + [p for p in parts_[1:] if p.area >= SLIVER]
                for j, r_ in enumerate(G1.tile(unary_union(parts_), G1.zfun_orig(P), cell=1e4, convex=False)):
                    q = dict(o); q['id'] = f"{o['id']}~i{j}"; q['poly'] = r_; keep.append(q)
                n_cut += 1; continue
            tris, _ = W.earclip(P[:, :2]); j = 0
            for t in tris:
                Tp = P[list(t)]; T = Polygon(Tp[:, :2])
                if T.area < 1e-8:
                    continue
                q_ = T.intersection(rest)
                if q_.area < 1e-4:
                    continue
                M_ = np.c_[Tp[:, :2], np.ones(3)]
                try:
                    cz = np.linalg.solve(M_, Tp[:, 2])
                except np.linalg.LinAlgError:
                    continue
                if abs(q_.area - T.area) < 1e-7:
                    rings_t = [W.valid_ring(Tp[:, :2] if T.exterior.is_ccw else Tp[::-1, :2], Tp[:, 2] if T.exterior.is_ccw else Tp[::-1, 2])]
                else:
                    zf_t = lambda xy, cz=cz: np.atleast_2d(xy) @ cz[:2] + cz[2]
                    rings_t = [G1.ring_z(c_, zf_t) for p_ in polys(q_, 1e-4) for c_ in G1.convex_pieces(shapely.set_precision(p_, 1e-4))]
                for r_ in rings_t:
                    if r_ is None:
                        continue
                    q = dict(o); q['id'] = f"{o['id']}~i{j}"; q['poly'] = r_; keep.append(q); j += 1
            n_cut += 1
    log.update(caps_dropped=n_drop, caps_cut=n_cut, caps_kept_under=n_under)
    for o in keep:
        if paint_planes and o.get('kind') == 'stuff' and o.get('poly') and str(o.get('category', '')).lower() in ('marking', 'lane_marking', 'crosswalk', 'ped_crossing'):
            P = poly3(o)
            if P.ndim == 2 and len(P) >= 3:
                ch = False
                for h_, pl_ in paint_planes:
                    m_ = shapely.contains_xy(h_.buffer(0.3), P[:, 0], P[:, 1])
                    if m_.any():
                        P[m_, 2] = pl_(P[m_, :2]) + 0.02; ch = True
                if ch:
                    o['poly'] = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in P]
    log['hatch_repaved'] = len(repaved); log['repaved'] = repaved
    s['objects'] = keep + new
    log['built'] = fixlog; log['pieces'] = cnt; log['shrubs'] = len(shrubs)
    log['secs'] = round(time.time() - t0, 1)
    json.dump(s, open(f'{a.out}/scene.json', 'w'))
    json.dump(log, open(f'{a.out}/m_raised_island_log.json', 'w'), indent=1)
    print(json.dumps(dict(key=a.key, islands=len(fixlog), shrubs=len(shrubs), pieces=cnt, secs=log['secs'])))

def main():

    import shutil
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--hatch', action='store_true'); a, _unk = ap.parse_known_args()
    HATCH[0] = a.hatch; os.makedirs(a.out, exist_ok=True)
    _gr4_main(['--in', a.inp, '--key', a.key, '--out', a.out + '/raw'])
    L = json.load(open(a.out + '/raw/m_raised_island_log.json'))
    n = len(L.get('built', [])) + len(L.get('repaved', []))
    if not n or not os.path.exists(a.out + '/raw/scene.json'):
        shutil.copy(a.inp, a.out + '/scene.json'); print(json.dumps(dict(key=a.key, islands=0))); return
    ref = json.load(open(a.inp)); s = json.load(open(a.out + '/raw/scene.json'))
    import m_ground_carry_ds as GC_
    clog = GC_.carry(s, ref); json.dump(clog, open(a.out + '/m_ground_carry_log.json', 'w'), indent=1, default=str)
    import m_ground_reland as RL_
    s, rlog = RL_.fix(s, dict(key=a.key, ref=ref)); json.dump(rlog, open(a.out + '/m_ground_reland_log.json', 'w'), indent=1, default=str)
    json.dump(s, open(a.out + '/scene.json', 'w'))
    print(json.dumps(dict(key=a.key, islands=len(L.get('built', [])), shrubs=L.get('shrubs'), repaved=len(L.get('repaved', [])))))

if __name__ == '__main__':
    main()
