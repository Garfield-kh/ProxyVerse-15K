"""W7 shared helpers (FINAL121_v2): building footprint components, forbidden zone, OSM / Overture footprints, evidence-based depth.
Generic rules only (no scene ids).  Reuses W2's w2lib (scene IO, LiDAR, CLI)."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w2lib as W
from w2lib import G

V3 = f"{W.P}/code/blockout_gold/gold_v2_bld/v3"
for _p in (f"{V3}/fp1", f"{V3}/fp1/_pylib", f"{V3}/checks", f"{V3}/exp_v24/waymo_geoloc"):
    if _p not in sys.path:
        sys.path.append(_p)

# check_all gate criteria (same numbers as geom_checks/check_all.py THIN / SLABWALL, not new ones)
THIN_W, THIN_H = 1.5, 4.0
SLAB_H, SLAB_HW, SLAB_W = 6.0, 4.0, 8.0
OTHER_SOLID_LOW = 2.5          # check_all OOB_ROAD 'low part' (bottom < 2.5 m above ground)
CAM_BUF = 2.5                  # ego swept box 4.6 x 1.9 m (check_all TRAJ_HIT) -> half length 2.3 m + 0.2
ROAD_BUF = 0.3                 # nuPlan DAC tolerance used by OOB_ROAD
DYN_BUF = 0.3
BLD_LIKE = ("building", "house", "facade", "wall", "fence")
VEG = ("tree", "bush", "vegetation", "hedge", "shrub", "plant", "palm")


def body_prims(o):
    pr = G.prims_of(o, static_only=False)
    body = [p for p in pr if p.get("sub") != "window_panel" and p.get("role", "body") == "body"] or pr
    return body


def components(o):
    """check_all-identical body footprint components: list of dict(C, W_in, H, zb, zt, idx=[body prim idx])"""
    from shapely.ops import unary_union, polylabel
    body = body_prims(o)
    if not body:
        return [], body
    fps = [G.footprint(p).buffer(0) for p in body]
    F = unary_union([f for f in fps if not f.is_empty]).buffer(0)
    if F.is_empty:
        return [], body
    zr = [G.prim_zrange(p) for p in body]
    out = []
    for C in getattr(F, "geoms", [F]):
        if C.area < 0.05:
            continue
        idx = [i for i, f in enumerate(fps) if f.intersects(C)]
        zb = min(zr[i][0] for i in idx) if idx else 0.0; zt = max(zr[i][1] for i in idx) if idx else 0.0
        try:
            Win = 2 * C.boundary.distance(polylabel(C, tolerance=0.02))
        except Exception:
            Win = 0.0
        out.append(dict(C=C, W_in=Win, H=zt - zb, zb=zb, zt=zt, idx=idx, fps=[fps[i] for i in idx]))
    return out, body


def gate_kind(c):
    if c["W_in"] < THIN_W and c["H"] > THIN_H:
        return "THIN"
    if c["H"] > SLAB_H and c["H"] / max(c["W_in"], 1e-3) > SLAB_HW and c["W_in"] < SLAB_W:
        return "SLABWALL"
    return None


def axes(C):
    """minimum rotated rectangle: unit long axis u, normal n, centre, [u0,u1], [n0,n1]"""
    xy = np.asarray(C.minimum_rotated_rectangle.exterior.coords)[:4]
    e0, e1 = xy[1] - xy[0], xy[2] - xy[1]
    u = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    u = u / max(np.linalg.norm(u), 1e-9); n = np.array([-u[1], u[0]])
    pu, pn = xy @ u, xy @ n
    return u, n, (pu.min(), pu.max()), (pn.min(), pn.max())


def rect(u, n, ur, nr):
    from shapely.geometry import Polygon
    pts = [u * a + n * b for a, b in ((ur[0], nr[0]), (ur[1], nr[0]), (ur[1], nr[1]), (ur[0], nr[1]))]
    return Polygon(pts)


def _zone_poly(zf, names):
    import cv2
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    z = np.load(zf); lo = z["lo"].astype(float); res = float(z["res"])
    m = np.zeros(z[names[0]].shape, np.uint8)
    for nm in names:
        m |= (z[nm] > 0).astype(np.uint8)
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if len(c) < 3:
            continue
        rc = c.reshape(-1, 2).astype(float)            # (col = iy, row = ix)
        xy = np.c_[lo[0] + (rc[:, 1] + 0.5) * res, lo[1] + (rc[:, 0] + 0.5) * res]
        g = Polygon(xy).buffer(0)
        if not g.is_empty:
            out.append(g)
    return unary_union(out).buffer(res) if out else Polygon()


class Scene:
    """per-scene shared state: forbidden zone pieces, building footprints (for neighbours), OSM."""
    def __init__(self, S, key):
        from shapely.geometry import Polygon, LineString, Point
        from shapely.ops import unary_union
        self.key = key; self.S = S
        cams = W.cams_xy(S); self.cams = cams
        drv = []
        for o in S["objects"]:
            if G.is_flat_poly(o) and W.cat(o) in G.DRIVE_CATS:
                Pp = np.asarray(o["poly"], float)
                if Pp.ndim == 2 and len(Pp) >= 3:
                    g = Polygon(Pp[:, :2]).buffer(0)
                    if not g.is_empty:
                        drv.append(g)
        self.road = unary_union(drv).buffer(ROAD_BUF) if drv else Polygon()
        if len(cams) >= 2:
            self.camz = LineString(cams[:, :2]).buffer(CAM_BUF)
        elif len(cams) == 1:
            self.camz = Point(cams[0, :2]).buffer(CAM_BUF)
        else:
            self.camz = Polygon()
        dyn = []
        for o in S["objects"]:
            if str(o.get("kind", "")).lower() in ("dynamic", "human") or W.cat(o) in G.MOBILE:
                for b in (o.get("boxes") or []):
                    try:
                        p = dict(shape="box", c=np.asarray(b["center"], float), s=np.abs(np.asarray(b["size"], float)), R=np.asarray(b.get("R", np.eye(3)), float))
                        dyn.append(G.footprint(p).buffer(DYN_BUF))
                    except Exception:
                        pass
                for p in G.prims_of(o, static_only=False):
                    dyn.append(G.footprint(p).buffer(DYN_BUF))
        # every GT track box (vehicles / pedestrians / cyclists, labels/<seq>/objects_gt.json) as traj_replay replays them
        try:
            import traj_replay_check as _TR
            bx, _, _ = _TR.load_tracks(key)
            for (_f, tid, _c, _cl, _mv, c_, R_, s_) in bx:
                if tid == "ego":
                    continue
                dyn.append(G.footprint(dict(shape="box", c=c_, s=s_, R=R_)).buffer(DYN_BUF))
            self.gt_tracks = len(bx)
        except Exception as ex:
            self.gt_tracks = repr(ex)[:80]
        self.dyn = unary_union(dyn) if dyn else Polygon()
        # every other solid: building-like entities whole footprint; other static solids only their low parts
        self.ent_fp = {}; self.ent_low = {}
        for i, o in enumerate(S["objects"]):
            if G.is_flat_poly(o) or str(o.get("kind", "")).lower() in ("dynamic", "human") or W.cat(o) in G.MOBILE:
                continue
            ps = G.prims_of(o, static_only=False)
            if not ps:
                continue
            c = W.cat(o)
            if any(t in c for t in VEG):
                continue                     # vegetation: crowns overlap buildings in reality; trunks are checked by the tree tools
            if any(t in c for t in BLD_LIKE):
                self.ent_fp[i] = unary_union([G.footprint(p).buffer(0) for p in ps])
            else:
                z0 = min(G.prim_zrange(p)[0] for p in ps)
                low = [G.footprint(p).buffer(0) for p in ps if G.prim_zrange(p)[0] < z0 + OTHER_SOLID_LOW]
                if low:
                    self.ent_low[i] = unary_union(low)
        from shapely.strtree import STRtree
        self._items = [(i, g) for i, g in list(self.ent_fp.items()) + list(self.ent_low.items()) if not g.is_empty]
        self._tree = STRtree([g for _, g in self._items]) if self._items else None
        self.osm = None; self.osm_info = None
        # the review_v2 / bldkit zones of this key (road / ego-trajectory corridor; forb_inf = no-go for inferred geometry):
        # the same rasters rv2 hard 'over' measures, so the thickening never adds volume there
        self.zone = Polygon(); self.zone_inf = Polygon()
        zf = f"{W.P}/blockout/gold_seqrun_v20/gold_v2_bld/v3/final121/{key}/mat/data/zone.npz"
        if os.path.exists(zf):
            self.zone = _zone_poly(zf, ("road", "corridor")); self.zone_inf = _zone_poly(zf, ("forb_inf",))

    def forbidden(self, C, own_i, inferred=False):
        from shapely.ops import unary_union
        env = C.buffer(80.0)
        parts = [self.road.intersection(env), self.camz.intersection(env), self.dyn.intersection(env), self.zone.intersection(env)]
        if inferred:
            parts.append(self.zone_inf.intersection(env))
        if self._tree is not None:
            for j in self._tree.query(env):
                i, g = self._items[int(j)]
                if i != own_i:
                    parts.append(g)
        return unary_union([p for p in parts if not p.is_empty]) if parts else None

    def load_osm(self):
        if self.osm is not None:
            return self.osm
        from shapely.geometry import Polygon
        self.osm = []
        try:
            if self.key.startswith("nuscenes"):
                import nusc_xf
                B, _ = nusc_xf.load_osm(self.key, pad=120, refined=True)
                rx = nusc_xf.refine(self.key)
                self.osm_info = dict(src="OSM (nuScenes map frame, nusc_xf ICP-refined)", accepted=rx.get("accepted"), mode=rx.get("mode"))
            elif self.key.startswith("waymo"):
                import wg_osm
                B, _, rx = wg_osm.load(self.key, pad=120)
                self.osm_info = dict(src="Overture (waymo_geoloc located segment)", accepted=rx.get("accepted"))
            else:
                B = []
            self.osm = [g for g in (Polygon(b).buffer(0) for b in B if len(b) >= 3) if g.area > 4]
        except Exception as ex:
            self.osm_info = dict(error=repr(ex)[:160]); self.osm = []
        return self.osm


# ---------------------------------------------------------------- depth evidence (each returns list of candidates)
def ev_osm(SC, C, u, n, ur, nr, W_in):
    """OSM / Overture footprint that the sheet lies on (or on whose edge): building extent along the normal inside the sheet's strip."""
    out = []
    from shapely.geometry import Polygon
    L = ur[1] - ur[0]
    strip = rect(u, n, (ur[0] + 0.1 * L, ur[1] - 0.1 * L), (nr[0] - 80, nr[1] + 80))
    # the sheet must lie on the footprint (>= 50 % of its area within 1 m of it); the most specific (smallest) such footprint wins --
    # OSM also carries block / complex outlines around individual buildings, and a neighbour's outline that merely touches is no evidence
    own = sorted([O for O in SC.load_osm() if O.buffer(1.0).intersection(C).area >= 0.5 * C.area], key=lambda O: O.area)[:1]
    for O in own:
        if not O.intersects(C.buffer(1.5)):
            continue
        qu = np.asarray(O.exterior.coords) @ u
        if qu.max() - qu.min() > 2.0 * L + 2.0:
            continue        # the outline is a much wider building / block than this sheet's facade: its depth says nothing about this strip
        pc = O.intersection(strip)
        if pc.is_empty or pc.area < 1.0:
            continue
        # piece that touches the sheet (within 1.5 m)
        for g in getattr(pc, "geoms", [pc]):
            if g.is_empty or g.area < 1.0 or g.distance(C) > 1.5:
                continue
            q = np.asarray(g.exterior.coords) @ n
            for side in (+1, -1):
                d = (q.max() - nr[0]) if side > 0 else (nr[1] - q.min())
                if d > W_in + 0.5:
                    out.append(dict(src="osm", side=side, d=float(d), shape=O, conf="high" if (SC.osm_info or {}).get("accepted", True) else "med",
                                    detail=dict(osm_area=round(O.area, 1), piece_depth=round(float(q.max() - q.min()), 1))))
    return out


def ev_lidar(L, C, u, n, ur, nr, zb, zt, W_in, other_fp):
    """structure-class LiDAR (building / wall / fence: roof and side-facade returns) continuing behind the sheet, inside its strip."""
    out = []
    if not L.ok or L.ks is None:
        return out
    Lg = ur[1] - ur[0]; cu = 0.5 * (ur[0] + ur[1]); cn = 0.5 * (nr[0] + nr[1])
    ctr = u * cu + n * cn
    idx = L.ks.query_ball_point(ctr, 0.5 * Lg + 62.0)
    if not idx:
        return out
    X = L.Xs[idx]
    X = X[(X[:, 2] > zb + 1.0) & (X[:, 2] < zt + 2.0)]
    pu, pn = X[:, :2] @ u, X[:, :2] @ n
    m = (pu > ur[0] + 0.05 * Lg) & (pu < ur[1] - 0.05 * Lg)
    X, pu, pn = X[m], pu[m], pn[m]
    if len(X) and other_fp is not None and not other_fp.is_empty:
        import shapely
        keep = ~shapely.contains_xy(other_fp, X[:, 0], X[:, 1])
        X, pu, pn = X[keep], pu[keep], pn[keep]
    for side in (+1, -1):
        t = (pn - nr[0]) if side > 0 else (nr[1] - pn)        # distance from the far (opposite) face, i.e. total depth if the body reached there
        t = t[(t > W_in) & (t < 60.0)]
        if len(t) < 15:
            continue
        b = np.floor(t / 0.5).astype(int); h = np.bincount(b, minlength=121)
        occ = h >= 2; start = int(math.floor(W_in / 0.5))
        first = next((j for j in range(start, min(start + 5, len(occ))) if occ[j]), None)   # must start within 2 m of the sheet
        if first is None:
            continue
        end = first; gap = 0
        for j in range(first, len(occ)):
            if occ[j]:
                end = j; gap = 0
            else:
                gap += 1
                if gap > 4:
                    break
        d = (end + 1) * 0.5; npts = int(h[first:end + 1].sum())
        if d > W_in + 1.5 and npts >= 15:
            out.append(dict(src="lidar", side=side, d=float(d), conf="med", detail=dict(pts=npts, bins=int(occ[first:end + 1].sum()))))
    return out


def ev_neighbours(SC, own_i, C, u, R_NB=80.0, ANG=15.0, NMIN=3):
    """depth (OBB short side) of same-orientation, non-sheet buildings within 80 m in this scene: measured ones first.
    Data evidence of the street's building depth, low confidence; returns the median and IQR."""
    rows = []
    for i, o in enumerate(SC.S["objects"]):
        if i == own_i or W.cat(o) not in G.BLD_CATS:
            continue
        g = SC.ent_fp.get(i)
        if g is None or g.is_empty or g.distance(C) > R_NB:
            continue
        cs, _ = components(o)
        if not cs or any(gate_kind(c) for c in cs):
            continue
        for c in cs:
            uu, nn, ur_, nr_ = axes(c["C"])
            a = abs(math.degrees(math.atan2(uu[0] * u[1] - uu[1] * u[0], uu @ u)))
            a = min(a, 180 - a)
            if a > ANG or c["C"].area < 20:
                continue
            rows.append((nr_[1] - nr_[0], W.measured_entity(o), str(o.get("id"))))
    for meas, conf in ((True, "low-med"), (False, "low")):
        ds = [r[0] for r in rows if (r[1] or not meas)]
        if len(ds) >= NMIN:
            return dict(src="neighbour_measured" if meas else "neighbour", d=float(np.median(ds)), conf=conf,
                        detail=dict(n=len(ds), p25=round(float(np.percentile(ds, 25)), 1), p75=round(float(np.percentile(ds, 75)), 1),
                                    ids=[r[2] for r in rows if (r[1] or not meas)][:8]))
    return None


def away_side(SC, C, n):
    """+1 / -1: the side of the sheet facing away from the sensor path (the body of a facade seen from the road lies behind it)."""
    if not len(SC.cams):
        return +1
    from shapely.geometry import Point
    c = np.asarray(C.centroid.coords[0])
    d = np.linalg.norm(SC.cams[:, :2] - c, axis=1); j = int(np.argmin(d))
    return +1 if (c - SC.cams[j, :2]) @ n >= 0 else -1


def blockers(SC, C, u, n, ur, nr, side, W_in, own_i, dd=0.5):
    e = (rect(u, n, (ur[0] + 0.2, ur[1] - 0.2), (nr[0], nr[0] + W_in + dd)) if side > 0 else rect(u, n, (ur[0] + 0.2, ur[1] - 0.2), (nr[1] - W_in - dd, nr[1]))).difference(C.buffer(0.05))
    out = []
    for nm, g in (("road", SC.road), ("ego", SC.camz), ("dyn", SC.dyn), ("zone", SC.zone)):
        if e.intersection(g).area > 0.1:
            out.append(nm)
    if SC._tree is not None:
        for j in SC._tree.query(e):
            i, g = SC._items[int(j)]
            if i != own_i and e.intersection(g).area > 0.1:
                out.append("solid:" + str(SC.S["objects"][i].get("id")))
    return out


def fit_depth(C, u, n, ur, nr, side, d, forb, W_in, step=0.25):
    """largest depth <= d whose extension rectangle stays out of the forbidden zone (roads, ego corridor, trajectories, other solids)"""
    def ext(dd, ins=0.0):
        uu = (ur[0] + ins, ur[1] - ins)
        if side > 0:
            return rect(u, n, uu, (nr[0], nr[0] + dd))
        return rect(u, n, uu, (nr[1] - dd, nr[1]))
    def bad(dd):
        if forb is None or forb.is_empty:
            return False
        e = ext(dd, 0.2).difference(C.buffer(0.05))      # 0.2 m end inset: a neighbour abutting the sheet's ends is not an obstacle
        return e.intersection(forb).area > 0.1
    if not bad(d):
        return d, ext(d)
    lo, hi = W_in, d
    if bad(lo + step):
        return None, None
    while hi - lo > step:
        mid = 0.5 * (lo + hi)
        if bad(mid):
            hi = mid
        else:
            lo = mid
    return lo, ext(lo)


def clip_ext(C, u, n, ur, nr, side, d, forb, shape=None):
    """poly prisms: full-depth extension minus the forbidden zone, opened by 0.5 m (no slivers / fins), the part touching the sheet"""
    from shapely.ops import unary_union
    e = rect(u, n, ur, (nr[0], nr[0] + d)) if side > 0 else rect(u, n, ur, (nr[1] - d, nr[1]))
    if shape is not None:
        e = e.intersection(shape.buffer(0.3, join_style=2))     # OSM: the evidence's own outline, not its bounding strip
    if forb is not None and not forb.is_empty:
        e = e.difference(forb)
    e = e.buffer(-0.5, join_style=2).buffer(0.5, join_style=2)
    keep = [g for g in getattr(e, "geoms", [e]) if not g.is_empty and g.distance(C) < 0.6 and g.area > 1.0]
    if not keep:
        return None, None
    U = unary_union([C] + [g.buffer(0.6, join_style=2).intersection(e.buffer(0.6, join_style=2)) if False else g for g in keep])
    U = U.buffer(0.3, join_style=2).buffer(-0.3, join_style=2)
    if U.geom_type != "Polygon":
        U = max(U.geoms, key=lambda g: g.area)
    if forb is not None and not forb.is_empty:
        U = U.difference(forb.difference(C.buffer(0.05)))
        if U.geom_type != "Polygon":
            U = max(U.geoms, key=lambda g: g.area)
    q = np.asarray(U.exterior.coords) @ n
    return float(q.max() - q.min()), U


def free_space_depth(L, C, u, n, ur, nr, side, d, W_in, gd, REL=0.25, GD_MIN=0.5, STEP=1.0):
    """LiDAR free-space carving: a building cannot stand where the sensor saw open ground.  Walking away from the sheet in 1 m bins
    (inner 90 % of its length), the depth is cut at the first bin whose ground-class point density reaches 0.25x the ground density of
    the sheet's own 0.5-5 m ring.  Ring density < 0.5 pt/m2 (downsampled cloud too sparse here) -> no cut (cannot judge)."""
    if gd is None or gd < GD_MIN or not L.ok or L.kg is None:
        return d, "unjudged"
    Lg = ur[1] - ur[0]; u0, u1 = ur[0] + 0.05 * Lg, ur[1] - 0.05 * Lg
    ctr = u * (0.5 * (ur[0] + ur[1])) + n * (0.5 * (nr[0] + nr[1]))
    idx = L.kg.query_ball_point(ctr, 0.5 * Lg + d + 2.0)
    if not idx:
        return d, "no_ground_pts"
    X = L.Xg[idx]; pu, pn = X[:, :2] @ u, X[:, :2] @ n
    m = (pu > u0) & (pu < u1); pn = pn[m]
    t = (pn - nr[0]) if side > 0 else (nr[1] - pn)
    a = W_in + 0.5                      # first 0.5 m behind the sheet skipped (facade foot / mixed returns)
    while a + STEP <= d + 1e-6:
        c = int(((t >= a) & (t < a + STEP)).sum())
        if c / max((u1 - u0) * STEP, 1e-3) >= REL * gd:
            return a, "cut"
        a += STEP
    return d, "clear"
