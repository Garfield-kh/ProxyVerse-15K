#!/usr/bin/env python3
"""m_terrain_refit.py (generic fix for AD ground fragments, W-GFRAG, new file, original script unchanged)
Class: off-road terrain is thousands to tens of thousands of pieces stitched from several patch rounds / old ground / f16 apron / gfill, with incomplete coverage (sky showing), narrow gaps, isolated fragments and steps where it fails to meet the road.
Approach (rebuild the whole layer, no patching):
  1. Delete all terrain objects (terrain only; road / sidewalk / curb / crosswalk / markings / buildings / trees / vehicles untouched).
  2. One height field: 1 m grid, known values = existing road/sidewalk/curb top faces (so terrain meets them) > 25th percentile of LiDAR ground points (2 m ghost-point filter as in GR1)
     > old ground top faces (where there is no LiDAR, median 7 m + Gaussian smoothing); harmonic interpolation fills the rest, Gaussian 1 m, slope cap 0.6 (as GR1 terrain).
  3. New terrain = (camera trajectory convex hull + NEAR_BUF) - (road/sidewalk/curb/parking footprints), cut into convex pieces on a 4 m grid; outer ring to FAR_BUF uses a 4 m coarse field and 8 m grid (as GR1 far apron).
     The whole terrain sits TER_DROP (2 cm) below the field; at the road edge it is pressed under the road surface so it does not fight the road for pixels.
  Usage: m_terrain_refit.py --in scene.json --key KEY --out OUTDIR
"""
import argparse, json, os, sys, time
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPoint
from shapely.ops import unary_union
from scipy.ndimage import gaussian_filter, median_filter
from scipy.spatial import cKDTree

sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/outdoor_gold_v27/arch/GR1'))
import m_ground_rebuild as G   # only its functions are used (lidar_ground / build_field / limit_slope / tile / Field ...), its main is not run
W = G.W
G.STG = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')

NEAR_BUF = float(os.environ.get('TR_NEAR', '100')); FAR_BUF = float(os.environ.get('TR_FAR', '220'))
TER_DROP = 0.02; TER_SLOPE = 0.6; TER_THICK = 0.3; EDGE_IN = 1.0; EDGE_OUT = 5.0
EMB_SLOPE = 0.6; EDGE_MAXW = 25.0; BAND = float(os.environ.get('TR_BAND', '10')); BAND_CELL = 2.0   # r4: roadside transition width grows with the height difference (<= 35 deg), the transition band uses a 2 m grid
DROP_CATS = {'terrain'}
KEEP_GROUND = {'road', 'sidewalk', 'curb', 'parking', 'carpark', 'drivable_area', 'lane', 'ground', 'other_ground', 'grass', 'driveway', 'median'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); t0 = time.time()
    s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)
    log = dict(key=a.key, module='m_terrain_refit', src=a.inp)
    cam = np.array([[f['c2w'][0][3], f['c2w'][1][3]] for f in s['frames']])
    hull = MultiPoint(cam).convex_hull
    near = hull.buffer(NEAR_BUF, quad_segs=32); far = hull.buffer(FAR_BUF, quad_segs=32)

    keep, old_ter, kg = [], [], []
    for o in s['objects']:
        cat = str(o.get('category', '')).lower()
        is_flat = o.get('kind') == 'stuff' and o.get('poly') and not o.get('height')
        if is_flat and cat in DROP_CATS:
            old_ter.append(o); continue
        keep.append(o)
        if is_flat and cat in KEEP_GROUND:
            kg.append(o)
    kgu = unary_union([g for g in (Polygon(G.poly3(o)[:, :2]).buffer(0) for o in kg) if not g.is_empty]) if kg else Polygon()
    log.update(terrain_dropped=len(old_ter), kept_ground=len(kg))

    # ---- near height field (1 m)
    bx0, by0, bx1, by1 = near.bounds
    gx0, gy0 = np.floor(bx0) - 2, np.floor(by0) - 2
    nx, ny = int(np.ceil(bx1 - gx0)) + 3, int(np.ceil(by1 - gy0)) + 3
    gx, gy = np.meshgrid(gx0 + np.arange(nx) * G.RES, gy0 + np.arange(ny) * G.RES)
    nodes = np.c_[gx.ravel(), gy.ravel()]
    zkg = np.asarray(W.top_sampler(kg, res=1.0)(nodes), float) if kg else np.full(len(nodes), np.nan)
    try:
        X, lab, ng = G.lidar_ground(a.key); log['lidar_pts'] = len(X)
    except Exception as e:
        X = np.zeros((0, 3)); log['lidar_err'] = repr(e)[:200]
    vl = G.node_median(X, nodes, G.TER_PCT) if len(X) else np.full(len(nodes), np.nan)
    allold = old_ter + kg
    zo = np.asarray(W.top_sampler(allold, res=1.0)(nodes), float) if allold else np.full(len(nodes), np.nan)
    zr = zo.reshape(gx.shape)
    zf_ = np.where(np.isfinite(zr), zr, np.nanmedian(zr) if np.isfinite(zr).any() else 0.0)
    zs = gaussian_filter(median_filter(zf_, size=7, mode='nearest'), 1.5, mode='nearest')
    zo_s = np.where(np.isfinite(zr), zs, np.nan).ravel()
    if len(X):
        dmin, _ = cKDTree(X[:, :2]).query(nodes, distance_upper_bound=G.FB_D)
        fb = np.where(np.isinf(dmin), zo_s, np.nan)
    else:
        fb = zo_s
    known = np.where(np.isfinite(zkg), zkg, vl)
    Z = G.build_field(known, gx.shape, fb)
    Z = G.limit_slope(Z, TER_SLOPE)
    # roadside seam: within EDGE_IN m of road/sidewalk the terrain snaps to the nearest road top face, from EDGE_IN to EDGE_OUT m it blends linearly back to the field (no step / gap)
    kgm = np.isfinite(zkg).reshape(gx.shape)
    if kgm.any():
        from scipy.ndimage import distance_transform_edt
        dk = distance_transform_edt(~kgm)
        zk0 = zkg.reshape(gx.shape)
        zn = W.membrane(kgm, np.where(kgm, zk0, np.nanmedian(zk0[kgm])), ~kgm)   # harmonic extension of road top faces: continuous, does not break between two roads at different heights
        span = np.clip(np.abs(Z - zn) / EMB_SLOPE, EDGE_OUT - EDGE_IN, EDGE_MAXW)   # wider transition where the height difference is large (slope <= EMB_SLOPE)
        span = gaussian_filter(span, 3.0, mode='nearest')
        w = np.clip((dk * G.RES - EDGE_IN) / span, 0, 1)
        w = w * w * (3 - 2 * w)                                                      # smoothstep: tangent-continuous at both ends
        Z = w * Z + (1 - w) * zn
    fn = G.Field(Z, gx0, gy0)
    log['src_nodes'] = dict(kg=int(np.isfinite(zkg).sum()), lidar=int((np.isfinite(vl) & ~np.isfinite(zkg)).sum()), oldfb=int(np.isfinite(fb).sum()))

    def zt_near(xy):
        return fn(xy) - TER_DROP

    # ---- far field (4 m) for the ring near..far
    fx0, fy0, fx1, fy1 = far.bounds; R4 = G.FAR_RES
    fgx, fgy = np.meshgrid(np.arange(fx0 - R4, fx1 + 2 * R4, R4), np.arange(fy0 - R4, fy1 + 2 * R4, R4))
    fnodes = np.c_[fgx.ravel(), fgy.ravel()]
    inn = shapely.contains_xy(near, fnodes[:, 0], fnodes[:, 1])
    zfo = np.asarray(W.top_sampler(allold, res=1.0)(fnodes), float) if allold else np.full(len(fnodes), np.nan)
    kf = np.where(inn, fn(fnodes), zfo)
    Zf = G._limit_coarse(G.build_field(kf, fgx.shape))
    ffar = lambda xy: W.bilinear(Zf, fgx[0, 0], fgy[0, 0], R4, np.atleast_2d(np.asarray(xy, float))) - TER_DROP

    # ---- pieces
    hole = kgu.buffer(-G.EPS) if not kgu.is_empty else kgu
    tn = near.difference(hole) if not hole.is_empty else near
    tf = far.difference(near).difference(hole) if not hole.is_empty else far.difference(near)
    new = []; cnt = [0]
    def emit(rings, note):
        for r in rings:
            new.append(dict(id=f"tr1_terrain_{cnt[0]:05d}", category='terrain', kind='stuff', poly=r, thickness=TER_THICK,
                            provenance=dict(module='m_terrain_refit', note=note)))
            cnt[0] += 1
    band = kgu.buffer(BAND, quad_segs=8).intersection(tn) if not kgu.is_empty else Polygon()
    rest = tn.difference(band) if not band.is_empty else tn
    note = 'whole terrain layer: region minus road/sidewalk/curb; one smooth field (road tops > LiDAR ground > old surface)'
    emit(G.tile(band.buffer(G.GRID, join_style='mitre'), zt_near, cell=BAND_CELL), note + '; road-side band 2 m cells')
    emit(G.tile(rest.buffer(G.GRID, join_style='mitre'), zt_near), note)
    nn = cnt[0]
    emit(G.tile(tf.buffer(G.GRID, join_style='mitre'), ffar, cell=G.FAR_CELL), 'far ring: coarse field continuing the near terrain to the orbit view')
    log['pieces'] = dict(near=nn, far=cnt[0] - nn, lost=G.LOST[0])

    # ---- objects whose footing changed (report only; nothing is moved)
    oldtop = W.top_sampler(allold, res=1.0) if allold else None
    newtop = W.top_sampler(kg + new, res=1.0)
    pts = []
    for o in keep:
        if o.get('kind') == 'stuff' or not o.get('boxes'): continue
        b = o['boxes'][0]; c = b.get('center'); sz = b.get('size')
        if c and sz: pts.append((c[0], c[1], c[2] - sz[2] / 2))
    if pts and oldtop is not None:
        P = np.array(pts); zo_ = np.asarray(oldtop(P[:, :2]), float); zn_ = np.asarray(newtop(P[:, :2]), float)
        ok = np.isfinite(zo_) & np.isfinite(zn_)
        dz = zn_[ok] - zo_[ok]
        log['footing'] = dict(n=int(ok.sum()), up_gt30cm=int((dz > 0.3).sum()), down_gt30cm=int((dz < -0.3).sum()),
                              newly_supported=int((~np.isfinite(zo_) & np.isfinite(zn_)).sum()))
    s['objects'] = keep + new
    s.setdefault('fix_log', {})['m_terrain_refit_v39'] = {k: v for k, v in log.items() if k != 'src'}
    log['secs'] = round(time.time() - t0, 1)
    json.dump(s, open(f'{a.out}/scene.json', 'w'))
    json.dump(log, open(f'{a.out}/m_terrain_refit_log.json', 'w'), indent=1)
    print(json.dumps(log))


if __name__ == '__main__':
    main()
