#!/usr/bin/env python
"""dsev_gt2.py (GATE-DS GT2): DS-own-evidence versions of the registry items that used to judge DS against the gold scene.
Rule "DS own-evidence version": every item below reads only dataset evidence (official-map/LiDAR road zone of the key's
GT2 mat, LiDAR ground (adref ground.npz), camera-seg-labelled static LiDAR (staging points_static_sem.npz: cityscapes classes
2 building 3 wall 4 fence 5 pole 6 traffic_light 7 traffic_sign), building LiDAR of the mat) + the candidate scene itself.
Never gold scene data.  Same rule on every key.  Output schema = the frozen detector's (n, items) so regcore case_count is unchanged.
  road_intrusion  (D02 / GT1 D02b road part): frozen detectors.road_intrusion with the drivable mask = official map drivable (nuScenes) /
                  GR2 road polygons (Waymo) = the ground module's inputs, AND LiDAR road surface; instead of the gold road polygons.
  road_break_ref  (D18): eval_v2.0 road_break along the camera path (+-80 m) where the official map / GR2 has drivable; DS ground missing there.
  tree_carve_ref  (D20/D24): building LiDAR (mat bld_pts, closed 1 m) missing as building INSIDE the candidate's own building hull, under a
                  tree crown (+1 m) >= 3 m2  (was: gold building footprint).
  wall_to_bld_ref (D06): LiDAR wall/fence segments (sem 3/4 dominant cells, length >= 5 m) >= 50 % covered by candidate building masses.
  arm_miss_ref    (D16): LiDAR pole clusters (sem 5/6/7) whose points reach >= ARM m horizontally from the shaft above 3 m, matched (<= 2 m,
                  Hungarian, eval_v2.0 arm_missing_matched) to a candidate pole without an arm (crown-enclosed shafts arm := 0 as before)."""
import json, os, sys
import numpy as np
RE = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/registry_eval3')
sys.path.insert(0, RE)
import reglib as RL
import detectors as DT
from scipy import ndimage
GS = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20')
GT2_MATROOT = os.environ.get("GT2_MATROOT", (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds/mat'))
BEV = RL.BEV
ARM = float(os.environ.get("GT2_ARM", "4.0"))   # mast-arm reach; 1.5 m left 55 gold keys flagged by sign plates / signal heads
VERSION = "dsev_gt2 v2"


def _uv(g, xy):
    return np.floor((np.asarray(xy, float)[:, :2] - g.lo) / BEV).astype(int)


def _raster_pts(g, X, min_n=1):
    uv = _uv(g, X); ok = (uv[:, 0] >= 0) & (uv[:, 0] < g.W) & (uv[:, 1] >= 0) & (uv[:, 1] < g.H)
    c = np.zeros((g.H, g.W), np.int32); np.add.at(c, (uv[ok, 1], uv[ok, 0]), 1)
    return c if min_n is None else c >= min_n


def zone_road(ctx):
    """mat zone road (cell (i,j) <-> xy = lo + (i+.5, j+.5)*res, i = x) resampled onto ctx.grid (mask[row=y, col=x])."""
    f = f"{GT2_MATROOT}/{ctx.key}/mat/data/zone.npz"
    z = np.load(f); R = z["road"].astype(bool); lo = z["lo"]; res = float(z["res"]); g = ctx.grid
    xs = g.lo[0] + (np.arange(g.W) + 0.5) * BEV; ys = g.lo[1] + (np.arange(g.H) + 0.5) * BEV
    i = np.floor((xs - lo[0]) / res).astype(int); j = np.floor((ys - lo[1]) / res).astype(int)
    oi = (i >= 0) & (i < R.shape[0]); oj = (j >= 0) & (j < R.shape[1])
    m = np.zeros((g.H, g.W), bool)
    sub = R[np.clip(i, 0, R.shape[0] - 1)][:, np.clip(j, 0, R.shape[1] - 1)].T     # (H, W)
    m[:] = sub; m[~oj, :] = False; m[:, ~oi] = False
    return m


def sem_pts(key):
    z = np.load(f"{GS}/v2far/_staging/{key}/materials/points_static_sem.npz", allow_pickle=True)
    return np.asarray(z["xyz"], float), np.asarray(z["sem"])


GI = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs')


def map_drivable(ctx):
    """official map drivable area (nuScenes map export) / Waymo GR2 road polygons (the ground module's inputs: g4/g12/mods/ground_inputs)
    rasterised on ctx.grid: drivable_area + ped_crossing (+ carpark_area); driveways / walkways excluded."""
    import cv2
    g = ctx.grid; m = np.zeros((g.H, g.W), np.uint8)
    f = f"{GI}/map/{ctx.key}.json"
    if ctx.key.startswith("waymo") or not os.path.exists(f):
        f = f"{GI}/gr2/{ctx.key}.json"
    R = json.load(open(f)).get("regions") or {}
    for lay in ("drivable_area", "ped_crossing", "carpark_area"):
        geo = R.get(lay)
        if not geo:
            continue
        gs = geo.get("geometries") or [geo]
        polys = [p for q in gs if q.get("coordinates") for p in (q["coordinates"] if q.get("type") == "MultiPolygon" else [q["coordinates"]])]
        for poly in polys:
            for ri, ring in enumerate(poly):
                uv = ((np.asarray(ring, float)[:, :2] - g.lo) / BEV).astype(np.int32)
                cv2.fillPoly(m, [uv], 1 if ri == 0 else 0)
    return m.astype(bool)


def road_evidence(ctx):
    """drivable evidence = official map / GR2 drivable  AND  LiDAR road surface (static sem 'road' points, BEV closed 1 m):
    where the map says road and the LiDAR actually saw road surface."""
    if getattr(ctx, "_gt2_road", None) is None:
        g = ctx.grid; X, sm = sem_pts(ctx.key)
        lr = ndimage.binary_closing(_raster_pts(g, X[sm == 0], 1), iterations=4)
        ctx._gt2_road = map_drivable(ctx) & lr
    return ctx._gt2_road


class _EvRef:
    pass


def road_intrusion_ev(ctx):
    ev = _EvRef(); ev.mask = road_evidence(ctx)
    orig = DT.drivable
    DT.drivable = lambda c: (c.mask.astype(np.uint8) if isinstance(c, _EvRef) else orig(c))
    try:
        r = DT.road_intrusion(ctx, ref=ev)
    finally:
        DT.drivable = orig
    r["evidence"] = "official map / GR2 drivable AND LiDAR road"
    return r


def road_break_ev(ctx):
    g = ctx.grid; E2 = RL.E2
    pst, pnr = E2.stations(g, ctx.frames)
    vG = E2.band_frac(road_evidence(ctx), g, pst, pnr) >= 0.5
    vA = E2.band_frac(ctx.bev()["gnd"], g, pst, pnr) >= 0.5
    n, rr = E2.runs(~vA, vG)
    return dict(n=n, items=[dict(at=RL.R3(pst[s0]) if hasattr(RL, "R3") else list(map(float, pst[s0])), len_m=int(L)) for s0, L in rr][:40],
                missing_m=int(sum(L for _, L in rr)), evidence="official map / GR2 drivable AND LiDAR road")


def _bmask(ctx):
    g = ctx.grid; m = np.zeros((g.H, g.W), np.uint8)
    for mm in DT.bld_masses(ctx):
        m[mm["fp"]] = 1
    return m.astype(bool)


def tree_carve_ev(ctx, min_m2=3.0):
    import cv2
    g = ctx.grid
    X, sm = sem_pts(ctx.key); B = [X[np.isin(sm, (2, 3))]]          # = prep_data.py bld_pts recipe (static sem building/wall + lidar_seg 14)
    z = np.load(f"{GS}/v2far/_staging/{ctx.key}/materials/points.npz")
    if "lidar_seg" in z.files and (z["lidar_seg"] == 14).sum() > 1000:
        B.append(np.asarray(z["P"], float)[z["lidar_seg"] == 14][:, :3])
    B = np.concatenate(B)
    zg = RL.E2.gh_at(ctx.Z, g, B[:, :2]); B = B[B[:, 2] > zg + 2.0]
    gb = ndimage.binary_closing(_raster_pts(g, B, 2), iterations=4)
    ab = _bmask(ctx)
    hull = np.zeros((g.H, g.W), np.uint8)
    for mm in DT.bld_masses(ctx):
        pts = np.c_[mm["fp"][1], mm["fp"][0]].astype(np.int32)
        if len(pts) >= 3:
            cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    lost = gb & ~ab & hull.astype(bool)
    trees = {}
    for k, p in enumerate(ctx.P):
        if p["cls"] == RL.VEG and RL.TREE_RE.search(str(ctx.objs[p["oid"]].get("category", ""))):
            trees.setdefault(p["oid"], []).append(k)
    out = []
    for oi, ks in trees.items():
        fp = ndimage.binary_dilation(RL.raster_fp(ctx, ks).astype(bool), iterations=4)
        a = float((fp & lost).sum()) * BEV * BEV
        if a >= min_m2:
            C = np.array([ctx.P[k]["c"] for k in ks])
            out.append(dict(id=str(ctx.objs[oi].get("id")), carved_m2=round(a, 1), at=[round(float(v), 2) for v in C.mean(0)]))
    return dict(n=len(out), items=out, evidence="building LiDAR")


def wall_to_bld_ev(ctx, cover=0.5, min_len=5.0):
    g = ctx.grid; X, s = sem_pts(ctx.key)
    zg = RL.E2.gh_at(ctx.Z, g, X[:, :2]); up = X[:, 2] > zg + 0.3
    cw = _raster_pts(g, X[up & np.isin(s, (3, 4))], None); cb = _raster_pts(g, X[up & (s == 2)], None)
    W = (cw >= 3) & (cw > cb)
    lab, n = ndimage.label(ndimage.binary_dilation(W, iterations=2), structure=np.ones((3, 3)))
    bm = _bmask(ctx); out = []
    for i in range(1, n + 1):
        fp = (lab == i) & W
        ys, xs = np.nonzero(fp)
        if len(xs) < 4:
            continue
        L = max(np.ptp(xs), np.ptp(ys)) * BEV
        if L < min_len:
            continue
        c = float((fp & bm).sum()) / float(fp.sum())
        if c >= cover:
            xy = g.lo + (np.c_[xs.mean(), ys.mean()][0] + 0.5) * BEV
            out.append(dict(id=f"lidar_wall_{i}", covered=round(c, 2), len_m=round(L, 1), at=[round(float(v), 2) for v in xy]))
    return dict(n=len(out), items=out, evidence="LiDAR sem wall/fence")


def lidar_poles(ctx):
    g = ctx.grid; X, s = sem_pts(ctx.key)
    X = X[np.isin(s, (5, 6, 7))]
    if not len(X):
        return []
    zg = RL.E2.gh_at(ctx.Z, g, X[:, :2]); h = X[:, 2] - zg
    shaft = (h > 0.5) & (h < 3.0)
    occ = _raster_pts(g, X[shaft], 2)
    lab, n = ndimage.label(ndimage.binary_dilation(occ, iterations=1))
    uv = _uv(g, X); ok = (uv[:, 0] >= 0) & (uv[:, 0] < g.W) & (uv[:, 1] >= 0) & (uv[:, 1] < g.H)
    up = h > 3.0
    hl, _ = ndimage.label(ndimage.binary_dilation(_raster_pts(g, X[up], 1) | occ, iterations=1))   # arm = pole points ABOVE 3 m connected to the shaft
    P = []
    for i in range(1, n + 1):
        sel = ok.copy(); sel[ok] = lab[uv[ok, 1], uv[ok, 0]] == i
        sh = sel & shaft
        if sh.sum() < 10:
            continue
        c = np.median(X[sh, :2], 0)
        if np.linalg.norm(X[sh, :2] - c, axis=1).max() > 1.0:      # not a thin vertical shaft
            continue
        cu = _uv(g, c[None])[0]; hid = hl[cu[1], cu[0]]
        hi = ok & up; hi[ok] = hi[ok] & (hl[uv[ok, 1], uv[ok, 0]] == hid)
        dd = np.linalg.norm(X[hi, :2] - c, axis=1)
        arm = float(np.percentile(dd, 95)) if hid > 0 and (dd > 1.0).sum() >= 8 else 0.0
        P.append([float(c[0]), float(c[1]), arm if arm >= ARM else 0.0, f"lidar_pole_{i}"])
    return P


def arm_miss_ev(ctx):
    from ev2_score import arm_missing_matched
    PG = lidar_poles(ctx); PA = [list(p) for p in ctx.geo()["poles"]]
    ng = DT._crown_zero(ctx, PG); na = DT._crown_zero(ctx, PA)
    r = arm_missing_matched(PG, PA, arm=ARM)
    return dict(n=r["n_missing"], crown_enclosed_ev=ng, crown_enclosed_ds=na, n_ev_poles=len(PG),
                items=[dict(at=list(m["xy"]), id=m["id"], ev_arm=m["arm"], arm=m["ds_arm"]) for m in r["missing"]], evidence="LiDAR sem pole")


REPLACE = dict(road_intrusion=road_intrusion_ev, road_break_ref=road_break_ev, tree_carve_ref=tree_carve_ev,
               wall_to_bld_ref=wall_to_bld_ev, arm_miss_ref=arm_miss_ev)
