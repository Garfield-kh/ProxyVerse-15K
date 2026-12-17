#!/usr/bin/env python
"""m_streetbox_ds.py  (BLD-REBUILD3)  STREET_BOX: unexplained sidewalk street structures (bus-shelter ad panels, kiosks,
newspaper-box rows, low freestanding walls) -> one oriented template box each.  DS inputs only (static semantic LiDAR, scene, map lanes);
gold is never read.  Motivation (diag_px, eval-only): after BLD_RB removes oversize DS blocks, the laser loss on 4292/13186 is 2-3 m
sidewalk structures that the old blocks covered by accident.
Rule (v4: long side <= 8 m, short <= 2.5 m, <= 30 % vegetation returns in the box volume; v3: clusters split along the main axis at >= 0.75 m gaps, box = p3..p97 / p5..p95 extents; v2: no building/wall returns above it = freestanding; LiDAR road cells not used): static LiDAR returns 0.3..4.0 m above local ground, semantic class building/wall/fence/sign (not vegetation/vehicle/person/pole),
not explained by any scene solid (footprint +0.4 m, z range +-0.5 m), off the drivable mask (DS road caps, lane bands, map road regions,
LiDAR road), >= 2.5 m from the camera path; 0.5 m cells (>= 2 returns), 8-connected; cluster kept when >= 40 returns, top 1.8..4.0 m,
reaches down to <= 0.9 m, long side 1.0..14 m, short side <= 4 m, < 30 % inside a vehicle footprint.  Box = min-area rectangle + 0.1 m,
clipped off the drivable mask (>= 0.3 m), base = ground, top = p97.
  python m_streetbox_ds.py --in SCENE --out DIR --key KEY  -> DIR/scene.json + DIR/sb_log.json"""
import sys, os, json, argparse, collections, copy, math
import numpy as np
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, f'{D}/g4/bldrb'); sys.path.insert(0, f'{D}/g4/house')
import houselib as B2
from houselib import W
import m_bldv_ds as BV
from det_rb import prims
import shapely
from shapely.geometry import Polygon, LineString, MultiPoint
from shapely.ops import unary_union
from scipy import ndimage

KEEP = ('building', 'wall', 'fence', 'traffic_sign')
VEH = ('car', 'truck', 'bus', 'trailer', 'van', 'motorcycle', 'bicycle', 'vehicle')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); ap.add_argument('--key', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); k = a.key
    S = json.load(open(a.inp)); log = dict(key=k, inp=a.inp, rule='STREET_BOX v1')
    d = np.load(f'{W.STG}/{k}/materials/points_static_sem.npz'); cls = [str(x) for x in d['seg_classes']]; X = d['xyz'].astype(float); sem = d['sem']
    cams = np.array([f['c2w'] for f in json.load(open(f'{W.STG}/{k}/referee/frames.json'))['frames']])[:, :3, 3]
    path = LineString(cams[:, :2])
    dp = shapely.distance(shapely.points(X[:, :2]), path); m = dp < 60; X, sem, dp = X[m], sem[m], dp[m]
    # local ground: 2 m cells of road / sidewalk / terrain returns (median), nearest-filled
    gi = np.isin(sem, [cls.index(c) for c in ('road', 'sidewalk', 'terrain') if c in cls]); G = X[gi]
    lo = X[:, :2].min(0) - 4; cell = 2.0
    ij = ((G[:, :2] - lo) / cell).astype(int); n = ((X[:, :2].max(0) - lo) / cell).astype(int) + 3
    gs = np.zeros(n); gc = np.zeros(n); np.add.at(gs, (ij[:, 0], ij[:, 1]), G[:, 2]); np.add.at(gc, (ij[:, 0], ij[:, 1]), 1)
    gz = np.where(gc > 0, gs / np.maximum(gc, 1), np.nan)
    if np.isnan(gz).all(): gz[:] = np.percentile(X[:, 2], 5)
    idx = ndimage.distance_transform_edt(np.isnan(gz), return_distances=False, return_indices=True); gz = gz[tuple(idx)]
    gz = ndimage.median_filter(gz, 3)
    def g_at(P):
        q = ((P[:, :2] - lo) / cell).astype(int); q = np.clip(q, 0, np.array(gz.shape) - 1); return gz[q[:, 0], q[:, 1]]
    h = X[:, 2] - g_at(X)
    # drivable mask
    rc = []
    for o in S['objects']:
        if str(o.get('category', '')).lower() in ('road', 'crosswalk', 'drivable_area', 'lane', 'drivable') and len(o.get('poly') or []) >= 3:
            try: rc.append(Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0))
            except Exception: pass
    parts = rc + [LineString(P_).buffer(max(hw - 1.0, 0.5)) for P_, hw in B2._lines(k)]   # map lane bands -1 m: kerb-side kiosks sit on the band edge
    g = B2.map_regions(k)
    if g is not None and not g.is_empty: parts.append(g)
    DRV = unary_union(parts).buffer(0) if parts else Polygon()      # LiDAR road cells (+0.3 m) not used: they reach under kerb-side kiosks
    VG = np.isin(sem, [cls.index(c) for c in ('vegetation', 'terrain') if c in cls])
    BI = np.isin(sem, [cls.index(c) for c in ('building', 'wall') if c in cls])
    keep = np.isin(sem, [cls.index(c) for c in KEEP if c in cls]) & (h >= 0.3) & (h <= 4.0) & (dp >= 2.5)
    if not DRV.is_empty: keep &= ~shapely.contains_xy(DRV, X[:, 0], X[:, 1])
    # explained by existing solids
    VH = []
    for o in S['objects']:
        c = str(o.get('category', '')).lower(); kd = str(o.get('kind', '')).lower()
        if kd == 'dynamic':
            for b in (o.get('boxes') or [])[::3]:
                try:
                    cn = np.asarray(b['center'], float); sz = np.abs(np.asarray(b['size'], float)) / 2; Rm = np.asarray(b.get('R', np.eye(3)), float)
                    cs = np.array([[x, y, 0] for x in (-sz[0], sz[0]) for y in (-sz[1], sz[1])]) @ Rm.T + cn
                    VH.append(MultiPoint([tuple(q[:2]) for q in cs]).convex_hull.buffer(0.5))
                except Exception: pass
            continue
        try: pr = prims(o)
        except Exception: continue
        for fp, z0, z1 in pr:
            if fp is None or fp.is_empty: continue
            if c in VEH: VH.append(fp.buffer(0.5))
            if z1 - z0 < 0.3 or fp.area > 5e4: continue
            ii = np.nonzero(keep)[0]
            if not len(ii): break
            mm = shapely.contains_xy(fp.buffer(0.4), X[ii, 0], X[ii, 1]) & (X[ii, 2] >= z0 - 0.5) & (X[ii, 2] <= z1 + 0.5)
            keep[ii[mm]] = False
    VU = unary_union(VH).buffer(0) if VH else Polygon()
    Y = X[keep]; hy = h[keep]; sy = sem[keep]; log['cand_pts'] = int(len(Y))
    new = []; rej = collections.Counter()
    if len(Y):
        c2 = 0.5; q = ((Y[:, :2] - lo) / c2).astype(int); nn = q.max(0) + 2
        occ = np.zeros(nn, np.int32); np.add.at(occ, (q[:, 0], q[:, 1]), 1)
        lab, nl = ndimage.label(occ >= 2, structure=np.ones((3, 3))); pl = lab[q[:, 0], q[:, 1]]
        segs = []
        for l in range(1, nl + 1):          # v3: split each cell cluster along its main axis at >= 0.75 m gaps (kiosk / bin / newsstand apart)
            ii = np.nonzero(pl == l)[0]
            if len(ii) < 40: rej['n'] += 1; continue
            Q2 = Y[ii, :2] - Y[ii, :2].mean(0); w_, V_ = np.linalg.eigh(np.cov(Q2.T)); pu_ = Q2 @ V_[:, 1]
            bi = np.floor((pu_ - pu_.min()) / 0.25).astype(int); occ1 = np.bincount(bi) > 0
            lab1, n1 = ndimage.label(ndimage.binary_closing(occ1, np.ones(3)) | occ1)
            for s_ in range(1, n1 + 1): segs.append(ii[lab1[bi] == s_])
        for jj in segs:
            mm = np.zeros(len(Y), bool); mm[jj] = True
            if mm.sum() < 40: rej['n'] += 1; continue
            P = Y[mm]; hh = hy[mm]; top = float(np.percentile(hh, 97)); bot = float(np.percentile(hh, 3))
            if not (1.8 <= top <= 4.0): rej['top'] += 1; continue
            if bot > 0.9: rej['bot'] += 1; continue
            if top - bot < 1.4: rej['span'] += 1; continue
            c0 = P[:, :2].mean(0); w_, V_ = np.linalg.eigh(np.cov((P[:, :2] - c0).T)); u_, n_ = V_[:, 1], V_[:, 0]
            pu_ = (P[:, :2] - c0) @ u_; pn_ = (P[:, :2] - c0) @ n_
            a0, a1 = np.percentile(pu_, [3, 97]); b0, b1 = np.percentile(pn_, [5, 95])
            if b1 - b0 < 0.3: bm = 0.5 * (b0 + b1); b0, b1 = bm - 0.15, bm + 0.15
            rect = Polygon([tuple(c0 + u_ * x + n_ * y) for x, y in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))])
            cc = np.asarray(rect.exterior.coords)[:4]; e = [np.linalg.norm(cc[(i + 1) % 4] - cc[i]) for i in range(2)]; L_, Wd = max(e), min(e)
            if not (1.0 <= L_ <= 8.0) or Wd > 2.5: rej['size'] += 1; continue
            inb = shapely.contains_xy(rect.buffer(0.2), X[:, 0], X[:, 1]) & (h >= 0.3) & (h <= top + 0.3)
            nveg = int((inb & VG).sum()); nall = int(inb.sum())
            if nveg > 0.3 * max(nall, 1): rej['veg'] += 1; continue          # hedges / tree trunks+low crowns are not structures
            if not VU.is_empty and shapely.contains_xy(VU, P[:, 0], P[:, 1]).mean() >= 0.3: rej['veh'] += 1; continue
            zt0 = float(np.percentile(P[:, 2], 97)); RB_ = rect.buffer(1.0)
            nab = int((BI & (X[:, 2] > zt0 + 0.5) & (X[:, 2] < zt0 + 10) & shapely.contains_xy(RB_, X[:, 0], X[:, 1])).sum())
            if nab >= 0.3 * mm.sum(): rej['bldg_above'] += 1; continue     # ground floor of a facade, not a freestanding structure
            R = rect.buffer(0.1, join_style=2)
            if Wd < 0.3:   # thin panel: give it 0.3 m depth (no sub-0.3 m slabs)
                R = rect.buffer(0.15, join_style=2)
            if not DRV.is_empty and R.intersects(DRV):
                R2 = R.difference(DRV.buffer(0.3))
                R2 = max(getattr(R2, 'geoms', [R2]), key=lambda g: g.area) if not R2.is_empty else R2
                if R2.is_empty or R2.area < 0.6 * R.area: rej['drv'] += 1; continue
                R = R2.minimum_rotated_rectangle
            cc = np.asarray(R.exterior.coords)[:4]; v0 = cc[1] - cc[0]; v1 = cc[2] - cc[1]
            if np.linalg.norm(v0) < np.linalg.norm(v1): v0, v1 = v1, v0
            ya = math.atan2(v0[1], v0[0]); ca, sa = math.cos(ya), math.sin(ya); ctr = np.asarray(R.centroid.coords[0])
            zb = float(np.min(g_at(np.asarray(R.exterior.coords)))) - 0.05; zt = zb + 0.05 + top
            Ln, Wn = float(np.linalg.norm(v0)), float(max(np.linalg.norm(v1), 0.3))
            semc = collections.Counter(cls[i] for i in sy[mm]).most_common(2)
            cat_ = 'shelter' if (Ln >= 2.5 and top >= 2.2) else ('billboard' if Wn <= 0.5 else 'kiosk')
            new.append(dict(id=f'sbox_{len(new)}', category=cat_, kind='static', src='street_box_v1',
                            parts=[dict(shape='box', role='body', center=[round(float(ctr[0]), 3), round(float(ctr[1]), 3), round(0.5 * (zb + zt), 3)],
                                        size=[round(Ln, 3), round(Wn, 3), round(zt - zb, 3)], R=[[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], rgb=[0.55, 0.56, 0.58])],
                            boxes=[dict(frame=-1, center=[round(float(ctr[0]), 3), round(float(ctr[1]), 3), round(0.5 * (zb + zt), 3)], size=[round(Ln, 3), round(Wn, 3), round(zt - zb, 3)],
                                        R=[[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])],
                            meta=dict(rule='STREET_BOX v1 unexplained sidewalk LiDAR structure', n=int(mm.sum()), top=round(top, 2), sem=semc)))
    log['n_new'] = len(new); log['rej'] = dict(rej); log['new'] = [(o['id'], o['category'], o['parts'][0]['center'], o['parts'][0]['size'], o['meta']['n']) for o in new]
    S['objects'] += new
    json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/sb_log.json', 'w'), indent=1)
    print(json.dumps({x: log[x] for x in ('n_new', 'rej', 'cand_pts')}))


if __name__ == '__main__':
    main()
