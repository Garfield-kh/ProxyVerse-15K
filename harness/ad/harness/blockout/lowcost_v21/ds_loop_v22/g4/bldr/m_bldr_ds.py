#!/usr/bin/env python
"""m_bldr_ds (BLD-R): WHOLE REBUILD of DS buildings from LiDAR facade evidence (general rules only, no scene ids, never reads gold
scenes; DS input boundary active).
  1. drop every DS building / house / facade entity and every wall taller than WALL_KEEP_H (low walls, fences, railings kept);
     a dropped entity that carries a mounted object (sign, lamp arm ... touching it, bottom > 0.5 m above ground) is restored if no new
     block touches that object.
  2. evidence = static semantic LiDAR building / wall voxels (all frames fused) + for Waymo the GT lidar_segmentation 'building' sweep
     points; only points 1.5 .. 80 m above the LiDAR ground, outside the drivable / ego corridor.  0.5 m BEV raster, clusters = connected
     components after a 1 m closing.
  3. per cluster: facade principal direction (local PCA line histogram mod 90 deg; else street direction); front line per 1 m along-axis bin
     = the road-side 5th percentile; bins split into runs at gaps > GAP_SPLIT or front steps > STEP; each run -> one oriented rectangle:
     front = run median, depth = nuScenes OSM footprint behind the front (ICP-refined map frame) > LiDAR side / roof extent (p97 behind
     front, >= 3 m) > default 12 m (conf=low); height = p98 of the run's point heights above ground.
     DS sheets / volumes with no LiDAR evidence near them (far, out of the sweep) become facade lines of the same kind (default depth).
  4. hard constraints: rectangle shrunk (one side at a time, 0.25 m) out of: DS drivable + 1.5 m, LiDAR road cells, ego corridor + extended
     corridor, GT dynamic tracks, sidewalks (-0.3 m), tree trunks / low vegetation, every kept solid, every already placed block (no
     interpenetration); min side 3 m, depth >= H / 4; flat base 0.1 m under the lowest ground under the footprint (never floating).
  5. ground: bays / holes of the ground | building union (m_ground_edge rule, 12 m closing) that are new vs the input are filled with
     terrain slabs at the LiDAR / scene ground height.
CLI: python m_bldr_ds.py --in scene.json --out OUTDIR --key K [--steps rebuild,ds,gfill] | --detect-only"""
import os
if __name__ == '__main__':
    import sys as _s
    _s.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _b
    _b.activate()
import argparse, json, math, os, sys
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/bldv'))
import m_bldv_ds as BV
from m_bldv_ds import W, L7, G, cat
import shapely
from shapely.geometry import Polygon, Point, LineString, MultiPoint
from shapely.ops import unary_union
from scipy.spatial import cKDTree

WALL_KEEP_H = 6.0       # walls <= 6 m stay walls (sound walls / barriers, D06); taller walls are building facades (D05)
WALL_LONG = 15.0
CELL = 0.5
HZ0, HZ1 = 1.5, 80.0
MIN_CELLS = 24
BIN = 1.0
GAP_SPLIT, STEP = 5.0, 2.5
MIN_RUN = 3.0
DEF_D = 12.0
MIN_SIDE = 4.0         # check_all thin3 flags W <= 3 m
D_MAX = 40.0
HW = 4.0
TOP_PCT = 98


def drop_set(S, low):
    out = []
    for i, o in enumerate(S['objects']):
        c = cat(o)
        if G.is_flat_poly(o) or str(o.get('kind', '')).lower() in ('dynamic', 'human') or BV.is_rail(o): continue
        if c in ('building', 'house', 'facade', 'wall'):
            z = BV.zr(o)
            if z is None: continue
            if c != 'wall' or z[1] - z[0] > WALL_KEEP_H: out.append(i)
            else: low.append(i)
    return out


def load_evidence(key, Ld):
    STG = W.STG
    X = []
    try:
        d = np.load(f'{STG}/{key}/materials/points_static_sem.npz'); cls = [str(x) for x in d['seg_classes']]
        m = np.isin(d['sem'], [i for i, c in enumerate(cls) if c in ('building', 'wall')]); X.append(d['xyz'][m].astype(float))
    except Exception:
        pass
    src = ['static_sem']
    Xg = [Ld.Xg] if Ld.ok else []
    if key.startswith('waymo'):
        try:
            d = np.load(f'{STG}/{key}/materials/points.npz'); P = d['P']; s = d['lidar_seg']
            b = P[s == 14].astype(float); g = P[np.isin(s, [17, 18, 19, 20, 21, 22])].astype(float)
            def vox(A, v):
                if not len(A): return A
                k = np.floor(A / v).astype(np.int64); _, j = np.unique(k, axis=0, return_index=True); return A[j]
            X.append(vox(b, 0.25)); Xg.append(vox(g, 0.5)); src.append('waymo_lidar_seg14')
        except Exception:
            pass
    elif 'lidarxfer' in STEPS:
        # nuScenes: the static semantic voxels come from camera depth (spread); the LIDAR_TOP sweeps (points.npz, all frames, moving
        # objects removed) are crisp but unlabelled -> each sweep point takes the class of its nearest semantic voxel (<= 0.5 m)
        try:
            d = np.load(f'{STG}/{key}/materials/points_static_sem.npz'); cls = [str(x) for x in d['seg_classes']]
            V = d['xyz'].astype(float); sv = d['sem']
            P = np.load(f'{STG}/{key}/materials/points.npz')['P'].astype(float)
            k = np.floor(P / 0.25).astype(np.int64); _, j = np.unique(k, axis=0, return_index=True); P = P[j]
            dd, nn = cKDTree(V).query(P, k=1, distance_upper_bound=0.5)
            okk = np.isfinite(dd)
            bset = [i for i, c in enumerate(cls) if c in ('building', 'wall')]
            m = np.zeros(len(P), bool); m[okk] = np.isin(sv[nn[okk]], bset)
            X = [P[m]]; src = ['nusc_lidar_xfer_static_sem']
        except Exception:
            pass
    X = np.concatenate([x for x in X if len(x)]) if any(len(x) for x in X) else np.zeros((0, 3))
    Xg = np.concatenate([x for x in Xg if len(x)]) if any(len(x) for x in Xg) else np.zeros((0, 3))
    return X, Xg, src


class GGrid:
    """ground height field: 2 m cells, p10 of ground-class points, empty cells from the nearest filled cell"""
    def __init__(self, Xg, c=2.0):
        self.c = c
        if not len(Xg): self.kd = None; return
        k = np.floor(Xg[:, :2] / c).astype(np.int64)
        o = np.lexsort((Xg[:, 2], k[:, 1], k[:, 0])); k = k[o]; z = Xg[o, 2]
        u, st, cnt = np.unique(k, axis=0, return_index=True, return_counts=True)
        zz = np.array([z[s + int(0.1 * (n - 1))] for s, n in zip(st, cnt)])
        good = cnt >= 3
        self.xy = (u[good] + 0.5) * c; self.z = zz[good]; self.kd = cKDTree(self.xy) if len(self.xy) else None

    def __call__(self, xy):
        xy = np.atleast_2d(xy)
        if self.kd is None: return np.zeros(len(xy))
        _, j = self.kd.query(xy, k=1); return self.z[j]


def street_dir(SC, xy):
    c = SC.cams[:, :2]
    if len(c) < 2: return None
    j = int(np.argmin(np.linalg.norm(c - xy, axis=1))); a, b = c[max(j - 3, 0)], c[min(j + 3, len(c) - 1)]
    d = b - a
    return None if np.linalg.norm(d) < 1e-3 else math.atan2(d[1], d[0]) % (math.pi / 2)


def pca_dir(X):
    if len(X) < 40: return None
    if len(X) > 5000: X = X[np.random.default_rng(0).choice(len(X), 5000, replace=False)]
    kd = cKDTree(X); _, nb = kd.query(X, k=min(12, len(X))); ang = []
    for r in nb:
        Q = X[r] - X[r].mean(0); w, v = np.linalg.eigh(Q.T @ Q)
        if w[1] > 1e-6 and w[0] / w[1] < 0.05: ang.append(math.atan2(v[1, 1], v[0, 1]) % (math.pi / 2))
    if len(ang) < 25: return None
    h, e = np.histogram(ang, bins=90, range=(0, math.pi / 2)); hs = h + np.roll(h, 1) + np.roll(h, -1)
    k = int(np.argmax(hs))
    if hs[k] < 0.25 * len(ang): return None
    return float((e[k] + e[k + 1]) / 2)


WALLS = []


MAPD = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map')


def map_drivable(key):
    """DS copy of the official dataset map: drivable_area | ped_crossing | carpark_area (shapely, scene frame)"""
    from shapely.geometry import shape
    try:
        d = json.load(open(f'{MAPD}/{key}.json'))
    except Exception:
        return Polygon()
    gs = []
    for k in ('drivable_area', 'ped_crossing', 'carpark_area', 'road', 'crosswalk'):
        g = (d.get('regions') or {}).get(k)
        if not g: continue
        try: gs.append(shape(g).buffer(0))
        except Exception: pass
    return unary_union(gs) if gs else Polygon()


def open_ground(key, GG, cell=1.0):
    """LiDAR-seen open ground: 1 m cells of the fused sweeps (points.npz) with >= 4 returns within 0.3 m of the ground and none 1 .. 8 m
    above it (a building interior is never seen from the street; seen bare ground behind a facade line is a street / yard / plaza)"""
    import cv2
    try:
        P = np.load(f'{W.STG}/{key}/materials/points.npz')['P'].astype(float)
    except Exception:
        return Polygon()
    k = np.floor(P / 0.25).astype(np.int64); _, j = np.unique(k, axis=0, return_index=True); P = P[j]
    h = P[:, 2] - GG(P[:, :2])
    lo = P[:, :2].min(0) - 2; ij = ((P[:, :2] - lo) / cell).astype(int); shp = ij.max(0) + 3
    gl = np.zeros(shp, np.int32); gm = np.zeros(shp, np.int32)
    a = np.abs(h) <= 0.3; b = (h >= 1.0) & (h <= 8.0)
    np.add.at(gl, (ij[a, 0], ij[a, 1]), 1); np.add.at(gm, (ij[b, 0], ij[b, 1]), 1)
    gm = cv2.dilate((gm > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    M = ((gl >= 4) & (gm == 0)).astype(np.uint8)
    M = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cs, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); out = []
    for c in cs:
        if len(c) < 3: continue
        rc = c.reshape(-1, 2).astype(float); q = Polygon(np.c_[lo[0] + (rc[:, 1] + 0.5) * cell, lo[1] + (rc[:, 0] + 0.5) * cell]).buffer(0)
        if not q.is_empty and q.area >= 6: out.append(q)
    return unary_union(out) if out else Polygon()


def forb_base(SC, keep_idx, S):
    """forbidden zone (no building volume): drivable + margin, LiDAR road, ego corridor (+ extension), GT dynamic tracks, sidewalks,
    low vegetation / trunks, every kept solid"""
    parts = [SC.mapdrv.buffer(0.6) if not SC.mapdrv.is_empty else Polygon(), SC.road_x, SC.camz, SC.camx, (SC.path.buffer(4.5) if SC.path is not None else Polygon()), SC.dyn, SC.lroad] + list(EXTRA_FORB)
    WALLS.clear()
    if not SC.walk.is_empty: parts.append(SC.walk.buffer(-0.3))
    for i, o in enumerate(S['objects']):
        if i not in keep_idx or G.is_flat_poly(o) or str(o.get('kind', '')).lower() in ('dynamic', 'human'): continue
        ps = G.prims_of(o, static_only=False)
        if not ps: continue
        if cat(o) == 'wall':
            try:
                fw = unary_union([G.footprint(p).buffer(0) for p in ps]); q = np.asarray(fw.minimum_rotated_rectangle.exterior.coords)
                Lw = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1]))
            except Exception: Lw = 0
            if Lw >= WALL_LONG: WALLS.append(fw)    # kept walls are solids (never absorbed into a block: D06); long ones also veto their evidence
        veg = any(t in cat(o) for t in L7.VEG)
        z0 = min(G.prim_zrange(p)[0] for p in ps)
        for p in ps:
            zb = G.prim_zrange(p)[0]
            if veg and zb > z0 + 1.5: continue      # crowns may overhang a building; trunks / low shrubs may not stand in it
            try: parts.append(G.footprint(p).buffer(0.3 if veg else 0.2))
            except Exception: pass
    import re
    DR = re.compile(r"road|drivable|lane|crosswalk|ped_crossing|marking|carpark|parking|stop_line", re.I)
    for o in S['objects']:       # registry road_intrusion drivable mask (same regex) + 0.6 m
        if G.is_flat_poly(o) and o.get('poly') and len(o['poly']) >= 3 and DR.search(cat(o)) and not re.search(r'side|walk|curb', cat(o), re.I):
            try: parts.append(Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0).buffer(0.6))
            except Exception: pass
    parts = [p for p in parts if p is not None and not p.is_empty]
    return unary_union(parts).buffer(0) if parts else Polygon()


def shrink(u, n, ur, nr, forb, front_side, max_it=160):
    """shrink rectangle [ur]x[nr] (u/n frame) one side at a time by 0.25 m until its forbidden overlap <= 0.1 m2"""
    ur = list(ur); nr = list(nr)
    if forb.is_empty: return tuple(ur), tuple(nr)
    for _ in range(max_it):
        R = L7.rect(u, n, ur, nr)
        a0 = R.intersection(forb).area
        if a0 <= 0.1: return tuple(ur), tuple(nr)
        best = None
        for k, (i, d) in enumerate(((0, 0.25), (1, -0.25), (2, 0.25), (3, -0.25))):
            ur2 = list(ur); nr2 = list(nr)
            if i < 2: ur2[i] += d
            else: nr2[i - 2] += d
            if ur2[1] - ur2[0] < MIN_SIDE or nr2[1] - nr2[0] < MIN_SIDE: continue
            a = L7.rect(u, n, ur2, nr2).intersection(forb).area
            pen = 0.0 if (i >= 2 and (i - 2) == front_side) else 0.02    # tie -> move the road-side front back first
            if best is None or a + pen < best[0]: best = (a + pen, ur2, nr2)
        if best is None: return None
        ur, nr = best[1], best[2]
    return None


def cluster_runs(Xb, hz, SC, forb_road):
    """BEV clusters of building evidence -> facade runs [(u, n, side, u0, u1, front, pts_idx)]"""
    import cv2
    xy = Xb[:, :2]
    if len(xy) < 20: return [], {}
    lo = xy.min(0) - 3; ij = ((xy - lo) / CELL).astype(int); shp = ij.max(0) + 4
    g = np.zeros(shp, np.int32); np.add.at(g, (ij[:, 0], ij[:, 1]), 1)
    M = (g >= 2).astype(np.uint8)
    Mc = cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    Mc = cv2.dilate(Mc, np.ones((3, 3), np.uint8))
    nlab, lab = cv2.connectedComponents(Mc, connectivity=8)
    pl = lab[ij[:, 0], ij[:, 1]]
    runs = []; stats = dict(n_clusters=0, n_small=0, n_nodir=0)
    for c in range(1, nlab):
        idx = np.nonzero(pl == c)[0]
        if len(np.unique(ij[idx], axis=0)) < MIN_CELLS: stats['n_small'] += 1; continue
        stats['n_clusters'] += 1
        P = xy[idx]
        ya = pca_dir(P); src = 'lidar_pca'
        sd = street_dir(SC, P.mean(0))
        if ya is None:
            ya = sd; src = 'street'
            if ya is None: stats['n_nodir'] += 1; continue
        cands = [ya, ya + math.pi / 2]
        if sd is not None:
            cands = [max(cands, key=lambda a: abs(math.cos(a - sd)))]     # facades run along the street; side faces come from the depth
        for ang in cands:
            u = np.array([math.cos(ang), math.sin(ang)]); n = np.array([-u[1], u[0]])
            pu, pn = P @ u, P @ n
            # side away from the road: sign of the cluster offset from the nearest cam position along n
            cj = SC.cams[np.argmin(np.linalg.norm(SC.cams[:, :2] - P.mean(0), axis=1)), :2]
            side = 1 if (P.mean(0) - cj) @ n >= 0 else -1
            t = side * pn
            b = np.floor((pu - pu.min()) / BIN).astype(int)
            nb = b.max() + 1
            front = np.full(nb, np.nan); cnt = np.zeros(nb, int)
            for k in np.unique(b):
                m = b == k; cnt[k] = m.sum()
                if cnt[k] >= 3: front[k] = np.percentile(t[m], 5)
            ok = np.nonzero(np.isfinite(front))[0]
            if not len(ok): continue
            segs = []; cur = [ok[0]]
            for k in ok[1:]:
                med = np.median(front[cur[-5:]])
                if (k - cur[-1]) * BIN > GAP_SPLIT or abs(front[k] - med) > STEP:
                    segs.append(cur); cur = [k]
                else:
                    cur.append(k)
            segs.append(cur)
            for sg in segs:
                L = (sg[-1] - sg[0] + 1) * BIN
                if L < MIN_RUN: continue
                u0 = pu.min() + sg[0] * BIN; u1 = pu.min() + (sg[-1] + 1) * BIN
                f = float(np.median(front[sg]))
                m = (pu >= u0) & (pu < u1) & (t >= f - 1.0)
                runs.append(dict(ang=ang, u=u, n=n, side=side, u0=u0, u1=u1, front=f, idx=idx[m], L=L, dir_src=src,
                                 axis='primary' if ang is ya else 'secondary'))
    return runs, stats


def run_rect(r, Xb, hz, SC, osm):
    """depth / height of one facade run"""
    u, n, side = r['u'], r['n'], r['side']
    P = Xb[r['idx']]; t = side * (P[:, :2] @ n)
    beh = t - r['front']
    d_l = float(np.percentile(beh, 97)) if len(beh) >= 20 else 0.0
    H = float(np.percentile(hz[r['idx']], TOP_PCT)) if len(r['idx']) >= 10 else None
    # front line polygon, for OSM matching
    fl = side * r['front']
    C = L7.rect(u, n, (r['u0'], r['u1']), (fl - 0.5, fl + 0.5)) if side > 0 else L7.rect(u, n, (r['u0'], r['u1']), (fl - 0.5, fl + 0.5))
    d_o = None
    for O in sorted([O for O in osm if O.buffer(2.0).intersection(C).area >= 0.5 * C.area], key=lambda O: O.area)[:1]:
        q = np.asarray(O.exterior.coords)[:, :2]; tq = side * (q @ n) - r['front']
        if tq.max() > 2.0: d_o = float(min(tq.max(), D_MAX)); r['osm_area'] = round(O.area, 1)
    if d_o is not None: d, src, conf = d_o, 'osm', 'high'
    elif H is not None and d_l >= max(6.0, min(H / 3.0, 12.0)): d, src, conf = min(d_l, D_MAX), 'lidar_extent', 'med'
    else: d, src, conf = DEF_D, 'default', 'low'
    return d, src, conf, H, d_l


def place(u, n, side, u0, u1, front, d, forb, placed, push=3.0, res=0.5):
    """raster placement of a facade run: columns (0.5 m along u) x rows (0.5 m behind the front, the front may move back <= push m);
    per column the first free row and the free run behind it; consecutive columns with the same start (<= 0.5 m) and similar depth
    (<= 2 m) form one rectangle (start = max, depth = min); returns [(ur, nr)] in the u/n frame (possibly several = one rectilinear block)"""
    nu = int(math.ceil((u1 - u0) / res))
    if nu < 2: return []
    nd = int(math.ceil((d + push) / res))
    cu = u0 + (np.arange(nu) + 0.5) * res; ct = front + (np.arange(nd) + 0.5) * res
    R0 = L7.rect(u, n, (u0, u1), tuple(sorted((side * front, side * (front + d + push)))))
    env = R0.buffer(2.0)
    F = [forb.intersection(env)] + [p for p in placed if p.intersects(env)]
    F = [f for f in F if not f.is_empty]
    F = unary_union(F).buffer(0.25) if F else Polygon()
    CU, CT = np.meshgrid(cu, ct, indexing='ij'); XY = CU[..., None] * u + (side * CT)[..., None] * n
    bad = shapely.contains_xy(F, XY[..., 0].ravel(), XY[..., 1].ravel()).reshape(nu, nd) if not F.is_empty else np.zeros((nu, nd), bool)
    st = np.full(nu, -1); ln = np.zeros(nu, int); lim = int(push / res)
    for c in range(nu):
        fr = np.nonzero(~bad[c, :lim + 1])[0]
        if not len(fr): continue
        a = fr[0]; b = a
        while b < min(nd, a + int(round(d / res))) and not bad[c, b]: b += 1
        st[c] = a; ln[c] = b - a
    ok = ln * res >= MIN_SIDE
    out = []; c = 0
    while c < nu:
        if not ok[c]: c += 1; continue
        e = c; s0 = st[c]; l0 = ln[c]; S_ = [st[c]]; L_ = [ln[c]]
        while e + 1 < nu and ok[e + 1] and abs(st[e + 1] - s0) <= 1 and abs(ln[e + 1] - l0) * res <= 2.0:
            e += 1; S_.append(st[e]); L_.append(ln[e])
        a = max(S_); b = min(s_ + l_ for s_, l_ in zip(S_, L_))
        if (e - c + 1) * res >= MIN_SIDE and (b - a) * res >= MIN_SIDE:
            t0, t1 = front + a * res, front + b * res
            out.append(((u0 + c * res, u0 + (e + 1) * res), tuple(sorted((side * t0, side * t1)))))
        c = e + 1
    return out


def gap_fill(blocks, forb, items, GMAX=8.0):
    """street-front continuity: two blocks on (nearly) the same axis (< 3 deg) whose road-side fronts are within 1.5 m and whose
    along-axis gap is 0.3 .. GMAX m get a closing block over the gap (depth = the overlap of both depth ranges, >= MIN_SIDE; height = the
    lower one) when the gap is free (forbidden zone, every other block)"""
    def ext(b, u, n):
        P = np.vstack([np.asarray(L7.rect(b['u'], np.array([-b['u'][1], b['u'][0]]), ur, nr).exterior.coords)[:4] for ur, nr in b['parts']])
        return (P @ u).min(), (P @ u).max(), (P @ n).min(), (P @ n).max()
    add = []; n0 = len(blocks)
    for a in range(n0):
        for c in range(a + 1, n0):
            A, Bb = blocks[a], blocks[c]
            if abs(abs(float(A['u'] @ Bb['u'])) - 1.0) > 1.4e-3: continue          # cos 3 deg
            u = A['u']; n = np.array([-u[1], u[0]])
            a0, a1, an0, an1 = ext(A, u, n); b0, b1, bn0, bn1 = ext(Bb, u, n)
            g0, g1 = (a1, b0) if b0 >= a1 else (b1, a0)
            if not (0.3 <= g1 - g0 <= GMAX): continue
            if min(abs(an0 - bn0), abs(an1 - bn1)) > 1.5: continue                 # fronts aligned (one side within 1.5 m)
            nr = (max(an0, bn0), min(an1, bn1))
            if nr[1] - nr[0] < MIN_SIDE: continue
            R = L7.rect(u, n, (g0 - 0.05, g1 + 0.05), nr)
            env = R.buffer(1.0)
            if forb.intersection(env).intersection(R).area > 0.1: continue
            if any(R.buffer(-0.1).intersects(x['fp']) for j, x in enumerate(blocks) if j not in (a, c)) or any(R.buffer(-0.1).intersects(x['fp']) for x in add): continue
            add.append(dict(u=u, parts=[((g0 - 0.05, g1 + 0.05), nr)], H=min(A['H'], Bb['H']), fp=R.buffer(0), src='gap_fill', conf='low', d_req=0.0, d_lidar=0.0, dir_src='neighbours', L=round(g1 - g0, 1), npts=0))
            items.append(dict(why='gap_fill', gap=round(g1 - g0, 1)))
    blocks += add


def regular_rects(F, ya=None, nmax=4):
    """oriented rectangle(s) of a footprint: axis = ya (rad) or its minimum rotated rectangle; one rectangle when it fills >= 75 %,
    else <= nmax greedy max rectangles of its 0.5 m raster (covering >= 85 % or None)"""
    if ya is None:
        u, n, ur, nr = L7.axes(F)
    else:
        u = np.array([math.cos(ya), math.sin(ya)]); n = np.array([-u[1], u[0]])
        P = np.asarray(F.convex_hull.exterior.coords)[:, :2]; ur = ((P @ u).min(), (P @ u).max()); nr = ((P @ n).min(), (P @ n).max())
    R0 = L7.rect(u, n, ur, nr)
    if F.area / max(R0.area, 1e-6) >= 0.75: return u, n, [(ur, nr)]
    res = 0.5; nu_ = int(math.ceil((ur[1] - ur[0]) / res)); nn = int(math.ceil((nr[1] - nr[0]) / res))
    if nu_ * nn > 400000: return u, n, None
    cu = ur[0] + (np.arange(nu_) + .5) * res; cn = nr[0] + (np.arange(nn) + .5) * res
    CU, CN = np.meshgrid(cu, cn, indexing='ij'); XY = CU[..., None] * u + CN[..., None] * n
    Mk = shapely.contains_xy(F, XY[..., 0].ravel(), XY[..., 1].ravel()).reshape(nu_, nn)
    mr = BV.max_rects(Mk, nmax=nmax, min_cells=60, cover=0.15)
    rects = [((ur[0] + r0 * res, ur[0] + r1 * res), (nr[0] + c0 * res, nr[0] + c1 * res)) for r0, r1, c0, c1 in mr]
    if not rects or unary_union([L7.rect(u, n, *r) for r in rects]).intersection(F).area < 0.70 * F.area: return u, n, None
    return u, n, rects


def dsvol_phase(S, E, drop, Xb, hz, SC, forb, placed, blocks, items, with_ev):
    """dropped DS closed volumes (every component >= MIN_SIDE wide): overlapping ones merged; regularised (axis = LiDAR facade direction
    when within 15 deg of the footprint's own, else its own) -> closed blocks; height = LiDAR p98 around it (>= 30 points) else its own top;
    with_ev=True: only volumes with >= 30 LiDAR building points within 2 m (placed before the facade runs); False: the rest"""
    vol = [i for i in drop if i in E and not E[i]['sheet'] and E[i]['H'] >= 3.0 and min(c['W_in'] for c in BV.comps(S['objects'][i]) or [{'W_in': 0}]) >= MIN_SIDE * 0.9]
    par = {i: i for i in vol}
    def f(i):
        while par[i] != i: i = par[i]
        return i
    for a in range(len(vol)):
        for b in range(a + 1, len(vol)):
            i, j = vol[a], vol[b]
            if E[i]['fp'].intersection(E[j]['fp']).area > 1.0: par[f(i)] = f(j)
    cl = {}
    for i in vol: cl.setdefault(f(i), []).append(i)
    kd = cKDTree(Xb[:, :2]) if len(Xb) else None
    groups = sorted(cl.values(), key=lambda m: -sum(E[i]['fp'].area for i in m))
    # an irregular merged cluster falls back to its members one by one (largest first; later ones shrink against the placed ones)
    expanded = []
    for mem in groups:
        F = unary_union([E[i]['fp'] for i in mem]).buffer(0)
        if len(mem) > 1 and (F.geom_type != 'Polygon' or regular_rects(F)[2] is None):
            expanded += [[i] for i in sorted(mem, key=lambda i: -E[i]['fp'].area)]
        else:
            expanded.append(mem)
    for mem in expanded:
        F = unary_union([E[i]['fp'] for i in mem]).buffer(0)
        if F.geom_type != 'Polygon': F = max(F.geoms, key=lambda g: g.area)
        if F.area < 15: continue
        c = np.asarray(F.centroid.coords[0]); idx = np.array(kd.query_ball_point(c, 0.5 * math.sqrt(F.area) * 1.5 + 2.0), int) if kd is not None else np.zeros(0, int)
        if len(idx): idx = idx[shapely.contains_xy(F.buffer(2.0), Xb[idx, 0], Xb[idx, 1])]
        if (len(idx) >= 30) != with_ev: continue
        ya0 = obb = math.atan2(*L7.axes(F)[0][::-1])
        ld = pca_dir(Xb[idx][:, :2]) if len(idx) >= 60 else None
        ya = None
        if ld is not None and BV.adiff(ld, obb % (math.pi / 2)) <= 15.0: ya = ld
        else:
            sd = street_dir(SC, c)
            if sd is not None and BV.adiff(sd, obb % (math.pi / 2)) <= 15.0: ya = sd
        u, n, rects = regular_rects(F, ya)
        if rects is None: items.append(dict(why='dsv_irregular', ids=[E[i]['id'] for i in mem])); continue
        H = float(np.percentile(hz[idx], TOP_PCT)) if len(idx) >= 30 else max(E[i]['z1'] - (E[i]['gmed'] if E[i]['gmed'] is not None else E[i]['z0']) for i in mem)
        if H < 3.0: continue
        env = F.buffer(3.0); Fz = unary_union([forb.intersection(env)] + [p for p in placed if p.intersects(env)])
        out = []
        cams = SC.cams[:, :2]
        for ur_, nr_ in rects:
            cj = cams[np.argmin(np.linalg.norm(cams - c, axis=1))] if len(cams) else c
            fs = 0 if (cj @ n) < 0.5 * (nr_[0] + nr_[1]) else 1
            r2 = shrink(u, n, ur_, nr_, Fz, fs)
            if r2 is None: continue
            R = L7.rect(u, n, *r2)
            if R.area < 15 or min(r2[0][1] - r2[0][0], r2[1][1] - r2[1][0]) < MIN_SIDE: continue
            out.append(r2); Fz = unary_union([Fz, R.buffer(0.25)])
        if not out: items.append(dict(why='dsv_no_room', ids=[E[i]['id'] for i in mem])); continue
        Rs = [L7.rect(u, n, *r).buffer(0) for r in out]; RU = unary_union(Rs)
        if RU.area < 0.5 * F.area: items.append(dict(why='dsv_shrunk', ids=[E[i]['id'] for i in mem])); continue
        placed += [R.buffer(0.25) for R in Rs]
        blocks.append(dict(u=u, parts=out, H=H, fp=RU, src='ds_volume' + ('+lidar_h' if len(idx) >= 30 else ''), conf='med', d_req=0.0, d_lidar=0.0,
                           dir_src='lidar' if ya is not None and ld is not None and ya == ld else ('street' if ya is not None else 'own_obb'), L=round(RU.length / 2, 1), npts=int(len(idx)), from_id=','.join(E[i]['id'] for i in mem)))
        items.append(dict(why='block_dsv', n_mem=len(mem), area=round(RU.area, 1), H=round(H, 1)))


def osm_phase(osm, Xb, hz, SC, forb, placed, blocks, items, osm_blk):
    """nuScenes OSM footprints (ICP-refined map frame) confirmed by LiDAR building evidence on their outline (>= 40 points >= 2.5 m above
    ground within 2 m of the outline): regularised to an oriented rectangle (fill >= 0.75) or <= 3 greedy max rectangles of the raster,
    axis = the footprint's own minimum rotated rectangle; height = p98 of the evidence within 2 m; shrunk out of the forbidden zone"""
    if not len(Xb): return
    kd = cKDTree(Xb[:, :2]); hi = hz >= 2.5
    cams = SC.cams[:, :2]
    for O in sorted(osm, key=lambda O: O.area):
        if O.area < 20 or O.area > 6000: continue
        if len(cams) and np.min(np.linalg.norm(cams - np.asarray(O.centroid.coords[0]), axis=1)) > 150: continue
        if sum(1 for Q in osm if Q is not O and Q.area < O.area and O.contains(Q.representative_point())) >= 2: continue   # block outline
        if any(O.intersection(p).area > 0.3 * O.area for p in osm_blk): continue
        ring = O.exterior; c = np.asarray(O.centroid.coords[0]); rr = math.sqrt(O.area) + 40
        idx = np.array(kd.query_ball_point(c, rr), int)
        if not len(idx): continue
        idx = idx[hi[idx]]
        P = Xb[idx][:, :2]
        on = shapely.contains_xy(O.buffer(2.0), P[:, 0], P[:, 1]) & ~shapely.contains_xy(O.buffer(-2.0), P[:, 0], P[:, 1]) if len(P) else np.zeros(0, bool)
        if on.sum() < 40: continue
        H = float(np.percentile(hz[idx[on]], TOP_PCT))
        if H < 2.5: continue
        u, n, ur, nr = L7.axes(O)
        R0 = L7.rect(u, n, ur, nr)
        if O.area / max(R0.area, 1e-6) >= 0.75:
            rects = [(ur, nr)]
        else:
            res = 0.5; nu_ = int(math.ceil((ur[1] - ur[0]) / res)); nn = int(math.ceil((nr[1] - nr[0]) / res))
            if nu_ * nn > 400000: continue
            cu = ur[0] + (np.arange(nu_) + .5) * res; cn = nr[0] + (np.arange(nn) + .5) * res
            CU, CN = np.meshgrid(cu, cn, indexing='ij'); XY = CU[..., None] * u + CN[..., None] * n
            Mk = shapely.contains_xy(O, XY[..., 0].ravel(), XY[..., 1].ravel()).reshape(nu_, nn)
            mr = BV.max_rects(Mk, nmax=3, min_cells=60, cover=0.15)
            rects = [((ur[0] + r0 * res, ur[0] + r1 * res), (nr[0] + c0 * res, nr[0] + c1 * res)) for r0, r1, c0, c1 in mr]
        env = O.buffer(3.0); F = unary_union([forb.intersection(env)] + [p for p in placed if p.intersects(env)])
        out = []
        for ur_, nr_ in rects:
            # front = the side nearer the sensor path
            cj = cams[np.argmin(np.linalg.norm(cams - c, axis=1))] if len(cams) else c
            fs = 0 if (cj @ n) < 0.5 * (nr_[0] + nr_[1]) else 1
            r2 = shrink(u, n, ur_, nr_, F, fs)
            if r2 is None: continue
            R = L7.rect(u, n, *r2)
            if R.area < 15 or min(r2[0][1] - r2[0][0], r2[1][1] - r2[1][0]) < max(MIN_SIDE, min(H / HW, 6.0)): continue
            out.append(r2); F = unary_union([F, R])
        if not out: items.append(dict(why='osm_no_room', area=round(O.area))); continue
        Rs = [L7.rect(u, n, *r).buffer(0) for r in out]; RU = unary_union(Rs)
        if RU.area < 0.5 * O.area: items.append(dict(why='osm_shrunk', area=round(O.area))); continue
        placed += [R.buffer(0.25) for R in Rs]; osm_blk.append(RU)
        blocks.append(dict(u=u, parts=out, H=H, fp=RU, src='osm_footprint', conf='high', d_req=round(nr[1] - nr[0], 1), d_lidar=0.0, dir_src='osm_mrr', L=round(ur[1] - ur[0], 1), npts=int(on.sum())))
        items.append(dict(why='block_osm', area=round(RU.area, 1), n_parts=len(out), H=round(H, 1)))


STEPS = []
EXTRA_FORB = []


def rebuild(S, key, use_ds=True):
    Ld, GR, SC, E = BV.analyse(S, key)
    SC.mapdrv = map_drivable(key)
    if key.startswith('waymo'):          # Waymo GT lidar_segmentation road + lane marker sweep points (all frames) -> drivable cells
        try:
            import cv2
            d = np.load(f'{W.STG}/{key}/materials/points.npz'); Pr = d['P'][np.isin(d['lidar_seg'], [18, 19])][:, :2].astype(float)
            if len(Pr) > 50:
                lo = Pr.min(0) - 2; ij = ((Pr - lo) / 1.0).astype(int); g = np.zeros(ij.max(0) + 3, np.int32); np.add.at(g, (ij[:, 0], ij[:, 1]), 1)
                Mr = cv2.morphologyEx((g >= 2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                cs, _ = cv2.findContours(Mr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); gg = []
                for c in cs:
                    if len(c) < 3: continue
                    rc = c.reshape(-1, 2).astype(float); q = Polygon(np.c_[lo[0] + (rc[:, 1] + 0.5), lo[1] + (rc[:, 0] + 0.5)]).buffer(0)
                    if not q.is_empty and q.area >= 4: gg.append(q)
                if gg: SC.mapdrv = unary_union([SC.mapdrv] + gg).buffer(0.5)
        except Exception:
            pass
    low = []; drop = set(drop_set(S, low))
    Xb, Xg, src = load_evidence(key, Ld); log = dict(evidence=dict(src=src, n=len(Xb)))
    GG = GGrid(Xg)
    hz = Xb[:, 2] - GG(Xb[:, :2]) if len(Xb) else np.zeros(0)
    road_no = unary_union([SC.road, SC.lroad, SC.camz]).buffer(0)
    ok = (hz >= HZ0) & (hz <= HZ1)
    if len(Xb):
        ok &= ~shapely.contains_xy(road_no.buffer(-0.5), Xb[:, 0], Xb[:, 1])
    Xb, hz = Xb[ok], hz[ok]; log['evidence']['n_used'] = int(len(Xb))
    # low pieces (walls <= 6 m, building sheets <= 6 m): a facade piece when the LiDAR building evidence along it rises >= 2 m above it
    # (the building behind is taller) -> rebuilt; otherwise a barrier / sound wall / low wall -> kept (building sheets re-labelled wall)
    kdb = cKDTree(Xb[:, :2]) if len(Xb) else None; relab = []
    for i, e in E.items():
        if i in drop and not (e['sheet'] and e['H'] <= WALL_KEEP_H): continue
        if i not in drop and i not in low: continue
        P = np.asarray(e['fp'].buffer(1.5).exterior.coords)[:, :2] if e['fp'].geom_type == 'Polygon' else None
        hv = None
        if kdb is not None:
            c = np.asarray(e['fp'].centroid.coords[0]); rr = 0.5 * math.hypot(*(np.ptp(np.asarray(e['fp'].convex_hull.exterior.coords)[:, :2], 0))) + 1.5 if e['fp'].convex_hull.geom_type == 'Polygon' else 3.0
            idx = np.array(kdb.query_ball_point(c, rr), int)
            if len(idx):
                inn = shapely.contains_xy(e['fp'].buffer(1.5), Xb[idx, 0], Xb[idx, 1]); idx = idx[inn]
            if len(idx) >= 15: hv = float(np.percentile(hz[idx], TOP_PCT))
        gz = e['gmed'] if e['gmed'] is not None else e['z0']
        if hv is not None and hv >= (e['z1'] - gz) + 2.0 and 'keeplow' not in STEPS: drop.add(i)
        else:
            drop.discard(i)
            if cat(S['objects'][i]) != 'wall': relab.append(i)
    log['n_drop'] = len(drop); log['relabel_wall'] = len(relab)
    keep_idx = set(range(len(S['objects']))) - drop
    forb = forb_base(SC, keep_idx, S)
    if 'noopen' not in STEPS:
        og = open_ground(key, GG); log['open_ground_m2'] = round(og.area)
        if not og.is_empty: forb = unary_union([forb, og]).buffer(0)
    osm = SC.load_osm() if key.startswith('nuscenes') else []
    log['osm'] = dict(n=len(osm), info=SC.osm_info)
    runs, st = cluster_runs(Xb, hz, SC, road_no); log['clusters'] = st
    # rank: both axes produce runs; a facade run is real where its points are dense along it -> prefer longer runs with more points
    for r in runs:
        r['score'] = r['L'] * min(len(r['idx']) / max(r['L'], 1), 30)
    runs.sort(key=lambda r: -r['score'])
    placed = []; blocks = []; items = []
    WALLU = unary_union(WALLS) if WALLS else None
    osm_blk = []
    if osm and 'osm' in STEPS:
        osm_phase(osm, Xb, hz, SC, forb, placed, blocks, items, osm_blk)
    OB = unary_union(osm_blk) if osm_blk else None
    if 'dsv' in STEPS:
        dsvol_phase(S, E, drop, Xb, hz, SC, forb, placed, blocks, items, True)
    for r in runs:
        if OB is not None:
            Pq = Xb[r['idx']][:, :2]
            near = shapely.contains_xy(OB.buffer(10.0), Pq[:, 0], Pq[:, 1]).mean() if len(Pq) else 0
            if near >= 0.6: items.append(dict(why='front_of_osm', L=r['L'])); continue   # fence / hedge line in front of a mapped building
        d, dsrc, conf, H, d_l = run_rect(r, Xb, hz, SC, osm)
        if H is None or H < 2.5: items.append(dict(why='low', L=r['L'])); continue
        P = Xb[r['idx']][:, :2]
        if placed:
            PU = unary_union([p for p in placed if p.distance(MultiPoint(P[::max(len(P) // 50, 1)]).envelope) < 2.0] or [Polygon()])
            if not PU.is_empty and shapely.contains_xy(PU.buffer(1.0), P[:, 0], P[:, 1]).mean() >= 0.6: items.append(dict(why='dup', L=r['L'])); continue
        if WALLU is not None and len(P) and shapely.contains_xy(WALLU.buffer(1.5), P[:, 0], P[:, 1]).mean() >= 0.5:
            items.append(dict(why='is_wall', L=r['L'])); continue        # the evidence is a kept long wall / barrier (D06), not a building
        rs = place(r['u'], r['n'], r['side'], r['u0'], r['u1'], r['front'], d, forb, placed)
        need = max(MIN_SIDE, min(H / HW, 6.0))
        rs = [(ur, nr) for ur, nr in rs if nr[1] - nr[0] >= need]
        if not rs: items.append(dict(why='no_room', L=r['L'], H=round(H, 1))); continue
        Rs = [L7.rect(r['u'], r['n'], ur, nr).buffer(0) for ur, nr in rs]; RU = unary_union(Rs)
        cov = shapely.contains_xy(RU.buffer(3.5), P[:, 0], P[:, 1]).mean() if len(P) else 0
        if cov < 0.5: items.append(dict(why='uncovered', L=r['L'], cov=round(float(cov), 2))); continue
        if RU.area < 15: items.append(dict(why='small')); continue
        placed += [R.buffer(0.25) for R in Rs]
        blocks.append(dict(u=r['u'], parts=rs, H=H, fp=RU, src=dsrc, conf=conf, d_req=round(d, 1), d_lidar=round(d_l, 1), dir_src=r['dir_src'], L=round(r['L'], 1), npts=int(len(r['idx']))))
        items.append(dict(why='block', dsrc=dsrc, conf=conf, n_parts=len(rs), area=round(RU.area, 1), H=round(H, 1)))
    log['n_runs'] = len(runs)
    if 'dsv' in STEPS:
        dsvol_phase(S, E, drop, Xb, hz, SC, forb, placed, blocks, items, False)
    # DS facade evidence where the LiDAR saw nothing (beyond the sweep): dropped DS sheets / volumes far from every LiDAR building point
    if use_ds:
        kd = cKDTree(Xb[:, :2]) if len(Xb) else None
        for i in sorted(drop, key=lambda i: -E[i]['fp'].area if i in E else 0):
            e = E.get(i)
            if e is None or e['H'] < 3.0: continue
            fp = e['fp']; c = np.asarray(fp.centroid.coords[0])
            if kd is not None and kd.query_ball_point(c, 8.0 + 0.5 * math.sqrt(fp.area), return_length=True) > 5: continue
            if any(fp.distance(p) < 2.0 for p in placed): continue
            u, nn_, ur, nrr = L7.axes(fp)
            ya = math.atan2(u[1], u[0]); sd = street_dir(SC, c)
            if sd is not None and BV.adiff(ya, sd) <= 15.0:
                k = round((ya - sd) / (math.pi / 2)); ya = sd + k * math.pi / 2; u = np.array([math.cos(ya), math.sin(ya)]); nn_ = np.array([-u[1], u[0]])
            Pp = np.asarray(fp.minimum_rotated_rectangle.exterior.coords)[:, :2]; pu, pn = Pp @ u, Pp @ nn_
            side = L7.away_side(SC, fp, nn_)
            W_in = pn.max() - pn.min()
            front = (pn.min() if side > 0 else pn.max()) * side
            if W_in >= MIN_SIDE: d = W_in; dsrc, conf = 'ds_volume', 'med'
            else: d = DEF_D; dsrc, conf = 'ds_sheet_default', 'low'
            if osm:
                C = fp.buffer(0.5)
                for O in sorted([O for O in osm if O.buffer(2.0).intersection(C).area >= 0.5 * C.area], key=lambda O: O.area)[:1]:
                    tq = side * (np.asarray(O.exterior.coords)[:, :2] @ nn_) - front
                    if tq.max() > 2.0: d = float(min(tq.max(), D_MAX)); dsrc, conf = 'osm', 'high'
            H = e['H']; need = max(MIN_SIDE, min(H / HW, 6.0))
            rs = [(ur, nr) for ur, nr in place(u, nn_, side, pu.min(), pu.max(), front, d, forb, placed) if nr[1] - nr[0] >= need]
            if not rs: items.append(dict(why='ds_no_room', id=e['id'])); continue
            Rs = [L7.rect(u, nn_, ur, nr).buffer(0) for ur, nr in rs]; R = unary_union(Rs)
            if R.area < 15: items.append(dict(why='ds_small', id=e['id'])); continue
            if fp.intersection(R.buffer(1.0)).area < 0.3 * fp.area and W_in >= MIN_SIDE: items.append(dict(why='ds_moved', id=e['id'])); continue
            placed += [x.buffer(0.25) for x in Rs]
            blocks.append(dict(u=u, parts=rs, H=H, fp=R, src=dsrc, conf=conf, d_req=round(d, 1), dir_src='ds_axis', L=round(pu.max() - pu.min(), 1), npts=0, from_id=e['id']))
            items.append(dict(why='block_ds', dsrc=dsrc, id=e['id']))
    # entities
    if 'gapfill' in STEPS:
        gap_fill(blocks, forb, items)
    # split each block into touching groups of parts (one entity per connected group: no disconnected pieces inside an entity)
    bl2 = []
    for b in blocks:
        Rs = [L7.rect(b['u'], np.array([-b['u'][1], b['u'][0]]), ur, nr).buffer(0) for ur, nr in b['parts']]
        grp = list(range(len(Rs))); 
        def f(i):
            while grp[i] != i: i = grp[i]
            return i
        for i in range(len(Rs)):
            for j in range(i + 1, len(Rs)):
                if Rs[i].distance(Rs[j]) < 0.1: grp[f(i)] = f(j)
        gs = {}
        for i in range(len(Rs)): gs.setdefault(f(i), []).append(i)
        for g in gs.values():
            bl2.append(dict(b, parts=[b['parts'][i] for i in g], fp=unary_union([Rs[i] for i in g]).buffer(0)))
    blocks = bl2
    new = []
    for k, b in enumerate(blocks):
        hull = b['fp'].convex_hull
        z0 = BV.base_z(GR, Ld, hull, None)
        gz = GG(np.asarray(hull.exterior.coords)[:, :2])
        if z0 is None: z0 = float(gz.min()) - 0.1
        else: z0 = min(z0, float(gz.min()) - 0.1)
        # check_all SLABWALL / thin3 + registry thin_bld: every part (and the whole mass) has height <= 3.8 x its narrow side when that side
        # is < 8 m -> a LiDAR height that the room cannot carry is clamped (conf low), never a tall thin wall
        Hc = b['H']
        for ur, nr in b['parts']:
            w = min(ur[1] - ur[0], nr[1] - nr[0])
            if w < 8.0: Hc = min(Hc, 3.8 * w)
        Lm = max(max(ur[1] for ur, _ in b['parts']) - min(ur[0] for ur, _ in b['parts']), 1e-3); dm = b['fp'].area / Lm
        if Lm >= 2 * dm: Hc = min(Hc, 3.8 * dm)
        if Hc < b['H'] - 0.05: b['h_clamped'] = round(b['H'], 1); b['conf'] = 'low'
        top = float(np.median(gz)) + Hc
        if top - z0 < 3.0: top = z0 + 3.0
        ent = BV.block_entity(f'bldr_{k:03d}', [(b['u'], ur, nr, z0, top) for ur, nr in b['parts']], 'BLD-R rebuild',
                              dict(depth_src=b['src'], conf=b['conf'], h_lidar_clamped=b.get('h_clamped'), d_req=b['d_req'], dir_src=b['dir_src'], facade_len=b['L'], n_pts=b['npts'],
                                   **({'from_id': b['from_id']} if 'from_id' in b else {})))
        ent['provenance']['src'] = 'm_bldr_ds BLD-R rebuild (LiDAR facade run -> closed block)'
        new.append(ent)
    log['n_blocks'] = len(new); log['by_src'] = {}
    for b in blocks: log['by_src'][b['src']] = log['by_src'].get(b['src'], 0) + 1
    log['items'] = items
    # mounted objects: restore a dropped carrier when no new block touches what it carried
    newfp = unary_union([b['fp'] for b in blocks]) if blocks else Polygon()
    restore = set()
    for i in drop:
        e = E.get(i)
        if e is None: continue
        for j, o in enumerate(S['objects']):
            if j in drop or G.is_flat_poly(o) or BV.bld_like(o) or any(t in cat(o) for t in L7.VEG) or str(o.get('kind', '')).lower() in ('dynamic', 'human'): continue
            ps = G.prims_of(o, static_only=False)
            if not ps: continue
            try: fo = unary_union([G.footprint(p).buffer(0) for p in ps])
            except Exception: continue
            if fo.is_empty or fo.distance(e['fp']) > 0.6: continue
            zb = min(G.prim_zrange(p)[0] for p in ps)
            gz = e['gmed'] if e['gmed'] is not None else e['z0']
            if zb - gz < 0.3: continue
            if newfp.is_empty or fo.distance(newfp) > 0.1: restore.add(i); break
    log['restored_carriers'] = [E[i]['id'] for i in restore]
    absorbed = []
    for i, o in enumerate(S['objects']):
        if i in drop or cat(o) != 'wall' or G.is_flat_poly(o): continue
        try: fo = unary_union([G.footprint(p).buffer(0) for p in G.prims_of(o, static_only=False)])
        except Exception: continue
        if fo.is_empty: continue
        pass
    drop |= set(absorbed); log['absorbed_walls'] = [S['objects'][i].get('id') for i in absorbed]
    drop -= restore
    # low DS sheets (<= WALL_KEEP_H tall) that no new block replaced stay as they were: barriers / sound walls, not buildings (D06)
    objs = []
    for i, o in enumerate(S['objects']):
        if i in drop: continue
        if i in relab:
            o = dict(o, category='wall', bldr_note='BLD-R: thin <= 6 m piece with no taller building evidence along it -> barrier / wall (was %s)' % cat(o))
        if (i in relab or i in low) and i in E and E[i]['lift'] is not None and 0.3 < E[i]['lift'] <= 3.0:
            lo_ = BV.land(dict(S, objects=S['objects']), (Ld, GR, SC, {i: E[i]}), {}, set())
            if i in lo_: o = dict(lo_[i], category=o.get('category'), **({'bldr_note': o['bldr_note']} if 'bldr_note' in o else {}))
        objs.append(o)
    objs += new
    S2 = dict(S, objects=objs)
    SC.dropped_fp = unary_union([E[i]['fp'] for i in drop if i in E]) if drop else Polygon()
    return S2, log, (Ld, GR, SC, GG)


def ground_fill(S0, S2, ctxs, log):
    """new GROUND_BAY / GROUND_HOLE regions (vs the input scene) -> terrain slabs (2 m cells clipped to the region) at ground height"""
    import m_ground_edge as GE
    Ld, GR, SC, GG = ctxs
    def regions(sc):
        U = GE.ground_union(sc); B = GE.bld_union(sc); GB = GE.ground_bld(U, B); OV = GE.overlay_union(sc); out = []
        if GB is None: return out
        bay = GE.closed(GB).difference(GB)
        if B is not None: bay = bay.difference(B)
        if OV is not None: bay = bay.difference(OV)
        out += [q for q in GE._polys(bay) if q.area >= GE.BAY_MIN]
        for g in GE._polys(GB):
            for r in g.interiors:
                h = Polygon(r)
                if h.area < GE.HOLE_MIN: continue
                un = h.difference(B) if B is not None else h
                if OV is not None: un = un.difference(OV)
                out += [q for q in GE._polys(un) if q.area >= GE.HOLE_MIN]
        return out
    r0 = unary_union(regions(S0)) if regions(S0) else Polygon()
    add = []
    zone = SC.dropped_fp.buffer(4.0)          # only where a dropped DS building stood (its ground hole), never new ground elsewhere
    drv = unary_union([SC.road, SC.mapdrv]).buffer(0.3)
    for q in regions(S2):
        nq = q.difference(r0.buffer(0.5)).intersection(zone)
        for g in GE._polys(nq):
            if g.area < 1.0: continue
            x0, y0, x1, y1 = g.bounds
            for cx in np.arange(math.floor(x0 / 2) * 2, x1, 2.0):
                for cy in np.arange(math.floor(y0 / 2) * 2, y1, 2.0):
                    c = Polygon([(cx, cy), (cx + 2, cy), (cx + 2, cy + 2), (cx, cy + 2)]).intersection(g.buffer(0.05))
                    for pc in GE._polys(c):
                        pc = pc.simplify(0.02)
                        if pc.area < 0.05: continue
                        xy = np.asarray(pc.exterior.coords)[:-1]
                        z = []
                        for p in xy:
                            v = GR.z(*p)
                            z.append(float(v) if v is not None and np.isfinite(v) else float(GG(p)[0]))
                        if max(z) - min(z) > 0.4: z = [float(np.median(z))] * len(z)     # no steep fill plate (D46): flat at the median
                        cg = 'road' if drv.contains(pc.representative_point()) else 'terrain'
                        add.append(dict(id=f'bldr_gfill_{len(add):05d}', category=cg, kind='stuff', poly=[[round(float(a), 3), round(float(b), 3), round(zz, 3)] for (a, b), zz in zip(xy, z)],
                                        thickness=0.1, provenance='fitted: BLD-R ground fill of a bay opened by the building rebuild (scene / LiDAR ground z)'))
    log['gfill'] = dict(n_cells=len(add), n_new_regions=len(regions(S2)), n_base_regions=len(regions(S0)))
    if add: S2 = dict(S2, objects=list(S2['objects']) + add)
    return S2


def gt_veh_hits(S2, key, out):
    """gate sv_bld_gtveh hard set on the candidate: footprints (+0.3 m) of GT vehicle boxes overlapping a BLD-R block"""
    import subprocess, tempfile
    SV = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/sv_v25')
    tf = os.path.abspath(f'{out}/_d56_cand.json'); json.dump(S2, open(tf, 'w'))
    code = ("import sys,json;sys.path.insert(0,%r);import sv_bldyield as B;S=json.load(open(%r));h,_=B.hard_set(%r,S);"
            "print('SVB'+json.dumps([dict(c=list(map(float,y['box'][0])),R=[list(map(float,r)) for r in y['box'][1]],s=list(map(float,y['box'][2])),b=y['blds']) for x in h for y in x['boxes']]))") % (SV, tf, key)
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PATCH_DIR', 'DS_GENERATOR_BOUNDARY')}
    r = subprocess.run([os.environ.get("PV_PY_GEOMCHK", sys.executable), '-c', code], capture_output=True, text=True, cwd=SV, env=dict(env, OMP_NUM_THREADS='2'))
    os.replace(tf, tf + '.done')
    line = [l for l in r.stdout.splitlines() if l.startswith('SVB')]
    if not line: return []
    out_ = []
    for y in json.loads(line[-1][3:]):
        if not any(str(b).startswith('bldr_') for b in y['b']): continue
        out_.append(G.footprint(dict(shape='box', c=np.asarray(y['c']), s=np.asarray(y['s']), R=np.asarray(y['R']))).buffer(0.3))
    return out_


def detect(S, key):
    d = BV.detect(S, key)
    d.pop('ids', None)
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', default='')
    ap.add_argument('--key', required=True); ap.add_argument('--steps', default='rebuild,ds,gfill'); ap.add_argument('--detect-only', action='store_true')
    a = ap.parse_args(); S = json.load(open(a.inp)); st = a.steps.split(',')
    if a.detect_only:
        print(json.dumps(dict(key=a.key, scene=a.inp, **detect(S, a.key)))); return
    os.makedirs(a.out, exist_ok=True)
    STEPS[:] = st
    S2, log, ctx = rebuild(S, a.key, use_ds='ds' in st)
    for it in range(2):            # self-check D56 (gate sv_bld_gtveh rule): a new block on a GT vehicle box -> box footprint forbidden, rebuild
        fps = gt_veh_hits(S2, a.key, a.out)
        log.setdefault('d56_pass', []).append(len(fps))
        if not fps: break
        EXTRA_FORB.extend(fps)
        S2, log2, ctx = rebuild(S, a.key, use_ds='ds' in st); log2['d56_pass'] = log['d56_pass']; log = log2
    if 'gfill' in st: S2 = ground_fill(S, S2, ctx, log)
    log['module'] = 'm_bldr_ds'; log['steps'] = st
    json.dump(S2, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/bldr_log.json', 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in log.items() if k != 'items'}, default=str))


if __name__ == '__main__':
    main()
