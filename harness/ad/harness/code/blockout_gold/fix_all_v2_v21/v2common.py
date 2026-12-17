#!/usr/bin/env python
"""fix_all_v2_v21 common: vectorised 'topmost ground polygon plane under xy' (same semantics as reland.Ground / the review tool dz_map.py:
ground categories = reland.GROUND_CATS minus marking / road_marking, plane = lstsq plane through the polygon vertices, topmost wins),
per-cell dz (built ground - LiDAR ground) and the regression-cell rule."""
import json, os, sys
import numpy as np
import shapely
from shapely.geometry import Polygon
P = os.environ["V2B_PROJ"]
G0 = f"{P}/blockout/gold_seqrun_v20"
O1 = f"{G0}/fix_all_v21"
O2 = f"{G0}/fix_all_v2_v21"
sys.path.insert(0, f"{P}/code/blockout_gold/ground_fix_v21")
GROUND_CATS = ("road", "drivable_area", "lane", "sidewalk", "walkway", "curb", "terrain", "grass", "ground", "parking", "carpark",
               "path", "crosswalk", "marking", "ped_crossing", "road_marking", "driveway")
# regression-cell rule (calibrated on the fix_all_v21 dz maps, see calib_reg.py / PROGRESS.md)
REG = dict(cell=5.0, deliv_ok=0.05, bad=0.10, nmin=50)
NMIN_DS = dict(waymo=50, nuscenes=100)   # split-half p95 of the cell median: Waymo n>=50 3.8 cm, nuScenes n 50-100 28 cm / n>=100 5.6 cm


def is_ground(c):
    c = str(c).lower()
    return any(c == g or c.startswith(g) for g in GROUND_CATS) and c not in ("marking", "road_marking")


class GroundV:
    def __init__(self, sc_or_objs):
        objs = sc_or_objs["objects"] if isinstance(sc_or_objs, dict) else sc_or_objs
        polys, B, ids = [], [], []
        for o in objs:
            if "poly" in o and is_ground(o.get("category", "")) and len(o["poly"]) >= 3:
                q = np.asarray(o["poly"], float)
                b = np.linalg.lstsq(np.c_[q[:, :2], np.ones(len(q))], q[:, 2], rcond=None)[0]
                p = Polygon(q[:, :2])
                if not p.is_valid:
                    p = shapely.make_valid(p)
                polys.append(p); B.append(b); ids.append(o.get("id"))
        self.polys = polys; self.B = np.array(B) if B else np.zeros((0, 3)); self.ids = ids
        self.tree = shapely.STRtree(polys) if polys else None

    def z(self, xy, chunk=200000):
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]; out = np.full(len(xy), np.nan)
        if self.tree is None:
            return out
        for s in range(0, len(xy), chunk):
            pts = shapely.points(xy[s:s + chunk]); ii, jj = self.tree.query(pts, predicate="intersects")
            if not len(ii):
                continue
            zz = self.B[jj, 0] * xy[s + ii, 0] + self.B[jj, 1] * xy[s + ii, 1] + self.B[jj, 2]
            o = np.full(len(pts), -np.inf); np.maximum.at(o, ii, zz); o[np.isinf(o)] = np.nan; out[s:s + chunk] = o
        return out


def layer_mask(gv_deliv, G, tol=1.0):
    """points on the delivered surface's own layer (|delivered - LiDAR| < tol): in two-level cells (overpass / roof points in the
    nuScenes geometric ground proxy) the regression-cell check compares the same layer for both versions"""
    d = gv_deliv.z(G[:, :2]) - G[:, 2]
    return np.isfinite(d) & (np.abs(d) < tol)


def cell_dz(gv, G, cell=None, nmin_pts=10, lmask=None):
    """per cell: median(built z - LiDAR z) over ALL LiDAR ground points in the cell that have a built ground polygon above/below;
    returns dict(ij=(n,2) int, dz=(n,), n=(n,) LiDAR count, nb=(n,) points with a built surface)"""
    cell = cell or REG["cell"]; zb = gv.z(G[:, :2]); d = zb - G[:, 2]
    ij = np.floor(G[:, :2] / cell).astype(np.int64); keys, inv, cnt = np.unique(ij, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
    o = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(keys)))]
    dz = np.full(len(keys), np.nan); nb = np.zeros(len(keys), int)
    for n in range(len(keys)):
        ix = o[st[n]:st[n + 1]]
        if lmask is not None and lmask[ix].sum() >= 5:
            ix = ix[lmask[ix]]
        v = d[ix]; v = v[np.isfinite(v)]; nb[n] = len(v)
        if cnt[n] >= nmin_pts and len(v) >= 5:
            dz[n] = float(np.median(v))
    return dict(ij=keys, dz=dz, n=cnt, nb=nb)


def regress(dd, dn, rule=None):
    """Regression cell: delivered |dz| <= deliv_ok and new |dz| >= bad, LiDAR count >= nmin (dd, dn from cell_dz on the same G)"""
    r = dict(REG); r.update(rule or {})
    assert np.array_equal(dd["ij"], dn["ij"])
    m = (dd["n"] >= r["nmin"]) & np.isfinite(dd["dz"]) & np.isfinite(dn["dz"]) & (np.abs(dd["dz"]) <= r["deliv_ok"]) & (np.abs(dn["dz"]) >= r["bad"])
    return m


def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d


def mark_margin(P3, gv):
    """min over the ground tiles under a marking polygon of (marking surface - tile plane), evaluated at the vertices of
    marking ∩ tile (both are planar there, so the minimum is at those vertices); the marking surface = its own lstsq plane.
    returns (margin m or None, tile index list)"""
    pg = Polygon(P3[:, :2]).buffer(0)
    if pg.is_empty:
        pg = shapely.MultiPoint(P3[:, :2]).convex_hull.buffer(0.01)
    if gv.tree is None:
        return None, []
    jj = gv.tree.query(pg, predicate="intersects")
    if not len(jj):
        return None, []
    bm = np.linalg.lstsq(np.c_[P3[:, :2], np.ones(len(P3))], P3[:, 2], rcond=None)[0]; worst = np.inf
    for j in jj:
        g = pg.intersection(gv.polys[j])
        if g.is_empty or g.area < 1e-6:
            continue
        pts = np.concatenate([np.asarray(q.exterior.coords)[:, :2] for q in (g.geoms if hasattr(g, "geoms") else [g]) if hasattr(q, "exterior")] or [np.zeros((0, 2))])
        if not len(pts):
            continue
        d = (pts @ bm[:2] + bm[2]) - (pts @ gv.B[j][:2] + gv.B[j][2]); worst = min(worst, float(d.min()))
    return (None if not np.isfinite(worst) else worst), jj


def worse(dd, dn, rule=None, by=0.10):
    """extension used for rollback (not the checker's rule): new |dz| at least 10 cm worse than delivered, any delivered |dz|"""
    r = dict(REG); r.update(rule or {})
    return (dd["n"] >= r["nmin"]) & np.isfinite(dd["dz"]) & np.isfinite(dn["dz"]) & (np.abs(dn["dz"]) - np.abs(dd["dz"]) >= by)
