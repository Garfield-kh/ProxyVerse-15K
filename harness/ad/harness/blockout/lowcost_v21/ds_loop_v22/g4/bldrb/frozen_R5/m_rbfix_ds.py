#!/usr/bin/env python
"""m_rbfix_ds.py  (BLD-REBUILD3)  RB_FIX: registry-class repairs on BLD_RB / STREET_BOX blocks (ids bldrb_* / sbox_*), scene-only input.
Classes (registry rows, each a general rule, no scene ids):
  D02b / road_intrusion bld_on_road : a block part over the scene road / crosswalk slabs (+0.3 m) retreats side-wise (box stays a box) until clear;
                                      parts that would lose > 60 % are dropped.
  D49 OFF_GROUND                    : under-foot ground slab share >= 0.5 and 3 m ring share >= 0.75 (same thresholds as the detector), else retreat
                                      toward the ground; dropped when impossible.
  bld_float / slab_float (lift)     : part bottom extended down to the local slab height - 0.1 m.
  v2 (building blocks): LiDAR road cells + camera road cells, LiDAR freestanding low-wall cells, standing DS walls/fences (D06), tree crown discs 1.0 r (D20/D24) join the road mask.
  D66 SLABWALL                      : H > 6 m, H / w > 4, w < 8 m -> height capped at max(6, 4 w).
  python m_rbfix_ds.py --in SCENE --out DIR  -> DIR/scene.json + DIR/fix_log.json"""
import os
import sys, json, argparse, math, collections
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
from scipy.spatial import cKDTree
GROUNDISH = ('terrain', 'road', 'crosswalk', 'sidewalk', 'curb', 'parking', 'grass', 'ground', 'marking', 'drivable_area')
ROADISH = ('road', 'crosswalk', 'drivable_area', 'drivable', 'lane')


def rect(c, R, L, W):
    u = np.array(R)[:2, 0]; u = u / max(np.linalg.norm(u), 1e-9); n = np.array([-u[1], u[0]]); c = np.asarray(c[:2])
    return Polygon([tuple(c + u * x * L / 2 + n * y * W / 2) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), u, n


def retreat(p, ok, maxloss=0.6, step=0.25):
    """shrink box part p along its own axes (one side at a time, the cheapest first) until ok(poly) holds; returns new part or None"""
    c = np.array(p['center'], float); L, W = float(p['size'][0]), float(p['size'][1])
    P0, u, n = rect(c, p['R'], L, W)
    if ok(P0): return p
    best = None
    for ax, sgn in ((0, 1), (0, -1), (1, 1), (1, -1)):
        dim = L if ax == 0 else W
        for t in np.arange(step, dim * maxloss + 1e-6, step):
            Ln, Wn = (L - t, W) if ax == 0 else (L, W - t)
            cn = c[:2] + (u if ax == 0 else n) * (-sgn * t / 2)
            Pn, _, _ = rect(cn, p['R'], Ln, Wn)
            if ok(Pn):
                if best is None or Ln * Wn > best[0]: best = (Ln * Wn, cn, Ln, Wn)
                break
    for t in np.arange(step, min(L, W) * maxloss / 2 + 1e-6, step):      # both pairs of sides (corner cases)
        Ln, Wn = L - 2 * t, W - 2 * t
        if Ln <= 0.5 or Wn <= 0.5: break
        Pn, _, _ = rect(c, p['R'], Ln, Wn)
        if ok(Pn):
            if best is None or Ln * Wn > best[0]: best = (Ln * Wn, c[:2], Ln, Wn)
            break
    if best is None or best[0] < (1 - maxloss) * L * W: return None
    q = json.loads(json.dumps(p)); q['center'] = [round(float(best[1][0]), 4), round(float(best[1][1]), 4), p['center'][2]]
    q['size'] = [round(float(best[2]), 4), round(float(best[3]), 4), p['size'][2]]; return q


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); ap.add_argument('--key', default='')
    a = ap.parse_args(); import os; os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.inp)); log = collections.Counter(); rows = []
    gp, rp, V = [], [], []
    for o in S['objects']:
        if not o.get('poly') or len(o['poly']) < 3: continue
        c = str(o.get('category', '')).lower()
        if c not in GROUNDISH: continue
        P = np.asarray(o['poly'], float)
        try: g = Polygon(P[:, :2]).buffer(0)
        except Exception: continue
        gp.append(g); V.append(P[:, :3] if P.shape[1] >= 3 else np.column_stack([P[:, :2], np.zeros(len(P))]))
        if c in ROADISH: rp.append(g)
    # v2 masks for building blocks only (not street boxes): LiDAR road returns (DS sensor, m_bldv_ds.lidar_road, 1 m cells +0.3 m),
    # standing DS walls / fences / barriers (registry D06: a wall is never swallowed by a building), tree crowns (D20/D24: 0.8 r disc)
    LR = Polygon(); WU = Polygon(); TU = Polygon(); WU0 = Polygon()
    if a.key:
        D_ = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
        sys.path.insert(0, f'{D_}/g4/bldrb'); sys.path.insert(0, f'{D_}/g4/house')
        import houselib as _B2, m_bldv_ds as _BV
        LR = _BV.lidar_road(a.key) or Polygon()
        import m_bldrebuild_ds as _RB          # camera road cells (camcache Mapillary road + DA3 depth), same construction as BLD_RB cam_road
        _, _, CR = _RB.cam_bld_points(a.key)
        fr_ = json.load(open(f'{_B2.W.STG}/{a.key}/referee/frames.json'))['frames']; path_ = shapely.LineString(np.array([f['c2w'] for f in fr_])[:, :2, 3])
        if CR is not None and len(CR):
            Q = CR[shapely.distance(shapely.points(CR[:, :2]), path_) <= 60.0]
            if len(Q):
                ij = np.floor(Q[:, :2]).astype(int); u_, cnt = np.unique(ij, axis=0, return_counts=True); u_ = u_[cnt >= 3]
                if len(u_): LR = unary_union([LR, unary_union([shapely.box(x, y, x + 1, y + 1) for x, y in u_]).buffer(0.3)])
        # freestanding low walls seen by the LiDAR (registry D06 class): 1 m cells with >= 5 wall / fence returns 0.5..3.5 m above the
        # cell's lowest return and no structure return above +4.5 m
        d_ = np.load(f'{_B2.W.STG}/{a.key}/materials/points_static_sem.npz'); cl_ = [str(x) for x in d_['seg_classes']]; X_ = d_['xyz'].astype(float); s_ = d_['sem']
        X_ = X_[shapely.distance(shapely.points(X_[:, :2]), path_) <= 70]; s_ = s_[shapely.distance(shapely.points(d_['xyz'][:, :2].astype(float)), path_) <= 70]
        ij = np.floor(X_[:, :2]).astype(int); key_ = ij[:, 0] * 100003 + ij[:, 1]
        o_ = np.argsort(key_); key_s = key_[o_]; Xs = X_[o_]; ss = s_[o_]; br = np.nonzero(np.diff(key_s))[0] + 1
        iw = [cl_.index(c) for c in ('wall', 'fence') if c in cl_]; ib = [cl_.index(c) for c in ('building', 'wall', 'fence', 'pole') if c in cl_]
        cells = []
        for seg in np.split(np.arange(len(key_s)), br):
            if len(seg) < 5: continue
            z = Xs[seg, 2]; z0 = z.min(); w = np.isin(ss[seg], iw) & (z > z0 + 0.5) & (z < z0 + 3.5)
            if w.sum() >= 5 and not (np.isin(ss[seg], ib) & (z > z0 + 4.5)).any():
                x, y = np.floor(Xs[seg[0], :2]); cells.append(shapely.box(x, y, x + 1, y + 1))
        if cells:
            LW = unary_union(cells); LW = unary_union([g for g in getattr(LW, 'geoms', [LW]) if g.area >= 4.0] or [Polygon()])
            WU0 = LW.buffer(0.3)
        else: WU0 = Polygon()
    wl, tl = [], []
    for o in S['objects']:
        c = str(o.get('category', '')).lower(); oid = str(o.get('id', ''))
        if oid.startswith(('bldrb_', 'sbox_')) or o.get('poly'): continue
        if c in ('wall', 'fence', 'barrier', 'railing', 'noise_barrier', 'guard_rail', 'guardrail'):
            for p in o.get('parts') or []:
                if p.get('shape') == 'box' and 'size' in p and 'R' in p:
                    wl.append(rect(p['center'], p['R'], p['size'][0], p['size'][1])[0])
        elif c in ('tree', 'palm'):
            for p in o.get('parts') or []:
                if p.get('shape') == 'ell' and 'size' in p:
                    r = 0.5 * min(p['size'][0], p['size'][1]); tl.append(shapely.Point(p['center'][0], p['center'][1]).buffer(r))
    WU = unary_union(wl + ([WU0] if a.key and not WU0.is_empty else [])).buffer(0.3) if (wl or (a.key and not WU0.is_empty)) else Polygon(); TU = unary_union(tl) if tl else Polygon()
    log['n_walls'] = len(wl); log['n_crowns'] = len(tl)
    GU = unary_union(gp).buffer(0); RU = unary_union(rp).buffer(0.3) if rp else Polygon(); V = np.vstack(V); KT = cKDTree(V[:, :2])

    def gz(poly):
        pts = np.vstack([np.asarray(poly.exterior.coords), np.asarray(poly.centroid.coords)])
        d, i = KT.query(pts[:, :2], k=8, distance_upper_bound=8.0); i = i[np.isfinite(d)]
        return float(np.min(V[i, 2])) if len(i) else None

    def sup_ok(P):
        A = P.area; ring = P.buffer(3.0).difference(P)
        return P.intersection(GU).area >= 0.5 * A and ring.intersection(GU).area >= 0.75 * ring.area
    road_ok0 = lambda P: RU.is_empty or P.intersection(RU).area <= 0.05
    def road_okb(P):
        if not road_ok0(P): return False
        for M_ in (LR, WU, TU):
            if not M_.is_empty and P.intersection(M_).area > 0.05: return False
        return True
    keep = []
    for o in S['objects']:
        oid = str(o.get('id', ''))
        if not (oid.startswith('bldrb_') or oid.startswith('sbox_')) or not o.get('parts'):
            keep.append(o); continue
        newp = []; road_ok = road_okb if oid.startswith('bldrb_') else road_ok0
        for p in o['parts']:
            if p.get('shape') != 'box': newp.append(p); continue
            q = retreat(p, lambda P: road_ok(P) and sup_ok(P))
            if q is None:
                q = retreat(p, road_ok)
                if q is None: log['drop_road'] += 1; rows.append((oid, 'drop_road')); continue
                Pq, _, _ = rect(q['center'], q['R'], q['size'][0], q['size'][1])
                if not sup_ok(Pq): log['drop_offground'] += 1; rows.append((oid, 'drop_offground')); continue
            if q is not p: log['retreat'] += 1; rows.append((oid, 'retreat', p['size'][:2], q['size'][:2]))
            Pq, _, _ = rect(q['center'], q['R'], q['size'][0], q['size'][1])
            z0 = q['center'][2] - q['size'][2] / 2; z1 = q['center'][2] + q['size'][2] / 2; g = gz(Pq)
            solid = 'portico' not in oid and str(q.get('role', 'body')) not in ('canopy', 'post', 'roof', 'roof_plane', 'eave')
            if solid and g is not None and z0 > g + 0.2 and z0 < g + 6.0:
                rows.append((oid, 'lift', round(z0 - g, 2))); z0 = g - 0.1; log['lift'] += 1
            w = min(q['size'][0], q['size'][1]); H = z1 - z0
            if solid and H > 6.0 and w < 8.0 and H / max(w, 1e-6) > 4.0:
                Hn = max(6.0, 4.0 * w - 0.01); rows.append((oid, 'slabwall', round(H, 1), round(Hn, 1))); z1 = z0 + Hn; log['slabwall'] += 1
            q = json.loads(json.dumps(q)); q['center'][2] = round((z0 + z1) / 2, 4); q['size'][2] = round(z1 - z0, 4); newp.append(q)
        if not [p for p in newp if p.get('shape') == 'box']: log['drop_entity'] += 1; continue
        o = dict(o); o['parts'] = newp
        if o.get('boxes') and len(o['boxes']) == 1 and len(newp) == 1:
            o['boxes'] = [dict(frame=-1, center=newp[0]['center'], size=newp[0]['size'], R=newp[0]['R'])]

        keep.append(o)
    S['objects'] = keep
    json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(dict(counts=dict(log), rows=rows), open(f'{a.out}/fix_log.json', 'w'), indent=0)
    print(json.dumps(dict(log)))


if __name__ == '__main__':
    main()
