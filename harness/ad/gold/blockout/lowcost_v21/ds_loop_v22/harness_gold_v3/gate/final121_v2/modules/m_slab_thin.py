#!/usr/bin/env python
"""m_slab_thin (W2, FINAL121_v2): slanted plates and paper-thin wall/building panels.  Zero-token, geometry + LiDAR, generic.
  D46 STEEP_GROUND  flat ground slab (poly, height < 0.3, not curb) whose plane is steeper than 35 deg over a rise > 1.0 m and that the LiDAR
                    ground does not confirm (every vertex with LiDAR ground within 0.5 m).  Source seen in FINAL121: f16 step H apron cells /
                    gfill / gf2 triangles whose corners were interpolated to the bottoms of raised entities (eaves, canopies) -> dark slanted
                    "plates" standing in front of buildings (0373 d11) and fan spikes.
                    fix (non-drivable slabs; road / crosswalk / marking are detect-only because GT vehicles were landed on them):
                      corners shared (0.3 m xy / 0.3 m z) with a sound slab are kept (step / ramp connectors: moving them opened sky holes
                      in 1019 orbit) and corners with an entity foot within 2.5 m / 0.3 m are kept (SUP_FLOAT); any other corner > 1 m off its reference is moved to it; reference = LiDAR ground (10th pct within
                      2 m, >= 10 pts) else median z of the non-steep ground vertices within 6 / 15 / 30 m; a small cell (<= 8 m2) still steep
                      after that is levelled at its median corner.  Nothing is removed.  log: steep_rez / steep_removed (= levelled) / steep_kept.
                    Ground layer -> also applied on frozen scenes.
  D47 THIN_PANEL    inferred (not measured) wall / fence / building entity whose every footprint component is a sheet (inscribed width < 0.6 m
                    for walls / fences, < 1.5 m for buildings; long side >= 6 m and >= 8x the width; height > 2.5 m), within 60 m of the camera
                    path, whose face carries < 0.1x (structure-class points: building / wall / fence) the LiDAR ground density of its own 0.5-5 m ring (the static cloud is downsampled,
                    so the rate is judged locally; ring density < 0.5 pt/m2 = too sparse to judge -> kept) -> no evidence the panel exists
                    (7988 plaza_wall_10018: 19.7 x 0.2 x 3.9 m diagonal wall, 0.26 pt/m2).
                    fix: whole entity removed; --frozen: detect / log only (frozen buildings and walls are not touched).
  CLI: python m_slab_thin.py --in IN/scene.json --out OUTDIR --key K [--detect-only] [--frozen]"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w2lib as W
from w2lib import G

SLOPE_DEG = 35.0; RISE = 1.0; LG_TOL = 0.5; NB_RS = (6.0, 15.0, 30.0); OUT_TOL = 1.0; CELL_MAX = 8.0; ATT_XY = 0.3; ATT_Z = 0.3; FOOT_R = 2.5; FOOT_Z = 0.3
PANEL_W_WALL = 0.6; PANEL_W_BLD = 1.5; PANEL_L = 6.0; PANEL_AR = 8.0; PANEL_H = 2.5; PANEL_DCAM = 60.0; PANEL_REL = 0.1; GD_MIN = 0.5
PANEL_CATS = ("wall", "fence", "building", "house", "facade")


def plane(P):
    A = np.c_[P[:, :2], np.ones(len(P))]
    co, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    return math.degrees(math.atan(math.hypot(co[0], co[1]))), float(P[:, 2].max() - P[:, 2].min())


def _poly(o):
    Pp = np.asarray(o["poly"], float)
    if Pp.ndim != 2 or len(Pp) < 3 or Pp.shape[1] < 3:
        return None
    return Pp


def steep_ground(S, L):
    out = []
    for i, o in enumerate(S["objects"]):
        if not W.is_ground_poly(o):
            continue
        Pp = _poly(o)
        if Pp is None:
            continue
        sl, zr = plane(Pp)
        if sl <= SLOPE_DEG or zr <= RISE:
            continue
        lg = [L.ground_z(v[:2]) for v in Pp]
        if all(g is not None for g in lg) and max(abs(g - v[2]) for g, v in zip(lg, Pp)) < LG_TOL:
            continue                       # LiDAR confirms the slope (real embankment)
        out.append(dict(code="STEEP_GROUND", reg="D46", id=o["id"], i=i, category=W.cat(o), slope=round(sl, 1), rise=round(zr, 2),
                        xy=[round(float(Pp[:, 0].mean()), 1), round(float(Pp[:, 1].mean()), 1)]))
    return out


def _panel_geom(o, ps):
    from shapely.ops import unary_union, polylabel
    fps = [G.footprint(p).buffer(0) for p in ps]
    U = unary_union([f for f in fps if not f.is_empty])
    comps = [g for g in getattr(U, "geoms", [U]) if not g.is_empty and g.area > 0]
    if not comps:
        return None
    res = []
    for g in comps:
        try:
            w = 2 * polylabel(g, tolerance=0.02).distance(g.exterior)
        except Exception:
            return None
        mr = g.minimum_rotated_rectangle; xy = np.asarray(mr.exterior.coords)[:4]
        Lg = max(np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1]))
        idx = [i for i, f in enumerate(fps) if f.intersects(g)]
        zr = [G.prim_zrange(ps[i]) for i in idx]
        H = max(z[1] for z in zr) - min(z[0] for z in zr)
        res.append((g, w, Lg, H))
    return res


def _nonground_pts(L, ps):
    """structure-class (building / wall / fence) LiDAR points inside the panel (+0.4 m), above its foot + 0.5 m"""
    if not L.ok or L.ks is None:
        return 0
    n = 0
    for p in ps:
        V = G.prim_vertices(p); lo, hi = V.min(0), V.max(0)
        idx = L.ks.query_ball_point(((lo + hi) / 2)[:2], float(np.linalg.norm((hi - lo)[:2]) / 2) + 0.4)
        if not idx:
            continue
        X = L.Xs[idx]; X = X[X[:, 2] > lo[2] + 0.5]
        if len(X):
            n += int(G.inside(p, X, 0.4).sum())
    return n


def thin_panels(S, L):
    from shapely.geometry import Point
    cams = W.cams_xy(S); out = []
    for i, o in enumerate(S["objects"]):
        c = W.cat(o)
        if not any(t in c for t in PANEL_CATS) or G.is_flat_poly(o) or str(o.get("kind", "")).lower() in ("dynamic", "human"):
            continue
        ps = G.prims_of(o, static_only=False)
        if not ps:
            continue
        geo = _panel_geom(o, ps)
        if not geo:
            continue
        wmax = PANEL_W_WALL if ("wall" in c or "fence" in c) else PANEL_W_BLD
        if not all(w < wmax and Lg >= PANEL_L and Lg >= PANEL_AR * max(w, 1e-3) for _, w, Lg, _ in geo):
            continue
        H = max(h for *_, h in geo)
        if H <= PANEL_H:
            continue
        if W.measured_entity(o):
            continue
        from shapely.ops import unary_union
        U = unary_union([g for g, *_ in geo])
        dcam = float(min(U.distance(Point(*c_[:2])) for c_ in cams[:: max(1, len(cams) // 60)])) if len(cams) else 1e9
        if dcam > PANEL_DCAM:
            continue
        face = sum(Lg * h for _, _, Lg, h in geo)
        n = _nonground_pts(L, ps); dens = n / max(face, 1e-3)
        gd = _ground_density(L, U)
        if gd is None or gd < GD_MIN or dens >= PANEL_REL * gd:
            continue                        # LiDAR too sparse here to judge, or the panel is as well sampled as the ground beside it
        out.append(dict(code="THIN_PANEL", reg="D47", id=o["id"], i=i, category=c, width=round(min(w for _, w, _, _ in geo), 2),
                        length=round(max(Lg for _, _, Lg, _ in geo), 1), H=round(H, 1), lidar_pts=n, dens=round(dens, 3), ground_dens=round(gd, 3), dcam=round(dcam, 1),
                        xy=[round(U.centroid.x, 1), round(U.centroid.y, 1)]))
    return out


def _ground_density(L, U):
    """LiDAR ground points per m2 in the 0.5..5 m ring around the panel footprint (the sensor's sampling rate right there)"""
    if not L.ok or L.kg is None:
        return None
    import shapely
    ring = U.buffer(5.0).difference(U.buffer(0.5))
    if ring.area <= 0:
        return None
    x0, y0, x1, y1 = ring.bounds
    idx = L.kg.query_ball_point([(x0 + x1) / 2, (y0 + y1) / 2], 0.5 * math.hypot(x1 - x0, y1 - y0))
    if not idx:
        return 0.0
    X = L.Xg[idx]
    return float(shapely.contains_xy(ring, X[:, 0], X[:, 1]).sum()) / ring.area


_LCACHE = {}


def lidar(key):
    if key not in _LCACHE:
        _LCACHE[key] = W.Lidar(key)
    return _LCACHE[key]


_TILE = __import__("re").compile(r"(~t-?\d+_-?\d+(_\d+)?|_pc\d+(g\d+)?)+$")   # GM4: m_poke_clip pieces <id>_pcN[gR] keep the parent surface exactly -> regrouped like tiles


def steep_ground_grouped(S, L):
    """I2: D46 judged per SOURCE slab.  m_ground_tri cuts a slab into 2 m tiles (<id>~t<i>_<j>): every tile of a strip that bridges
    two levels (gfill connector 1.5 m wide, 1.15 m step, 0016) is 'steep' on its own although the rendered surface is the same as the uncut
    slab (boundary z kept) -> the per-tile count inflated D46 N-fold (0016 0 -> 63 after _tri, no vertex moved).  Tiles are regrouped by their
    parent id and the parent is judged exactly like an uncut slab (plane over all its vertices, LiDAR confirmation on all of them).  Slabs
    without the tile suffix (incl. f16a apron cells, 2 m in the base too) are judged one by one as before."""
    out, groups = [], {}
    for i, o in enumerate(S["objects"]):
        if not W.is_ground_poly(o):
            continue
        oid = str(o.get("id", ""))
        if _TILE.search(oid):
            Pp = _poly(o)
            if Pp is not None:
                groups.setdefault(_TILE.sub("", oid), []).append((i, o, Pp))
    single = dict(S, objects=[o if not (W.is_ground_poly(o) and _TILE.search(str(o.get("id", "")))) else dict(o, category="curb") for o in S["objects"]])
    out = steep_ground(single, L)                    # tiles masked out (curb = not ground) -> untiled slabs exactly as before
    for pid, mem in groups.items():
        Pp = np.vstack([m[2] for m in mem])
        sl, zr = plane(Pp)
        if sl <= SLOPE_DEG or zr <= RISE:
            continue
        lg = [L.ground_z(v[:2]) for v in Pp]
        if all(g is not None for g in lg) and max(abs(g - v[2]) for g, v in zip(lg, Pp)) < LG_TOL:
            continue
        out.append(dict(code="STEEP_GROUND", reg="D46", id=pid, i=mem[0][0], tiles=len(mem), category=W.cat(mem[0][1]), slope=round(sl, 1),
                        rise=round(zr, 2), xy=[round(float(Pp[:, 0].mean()), 1), round(float(Pp[:, 1].mean()), 1)]))
    return out


PLATE_TOUCH = 0.3


def steep_plates(S, L):
    """I2: D46 hit unit = one slanted PLATE = a connected set of steep ground slabs (after the tile regrouping above).  A slope /
    connector between two ground levels re-meshed into 2 m cells (m_ground_edge apron, m_ground_tri tiles) is one plate, not one hit per
    cell: the per-slab count made the same rendered connector count 1 as one big gfill polygon in FINAL121 and 20-100 after re-meshing
    (0221 5 -> 216 while the orbit render is visibly smoother).  Slabs whose footprints touch (<= PLATE_TOUCH m) are merged."""
    hs = steep_ground_grouped(S, L)
    if len(hs) < 2:
        return hs
    from shapely.geometry import Polygon
    from shapely import STRtree
    geo = []
    for h in hs:
        if "tiles" in h:
            ids = [i for i, o in enumerate(S["objects"]) if str(o.get("id", "")).startswith(h["id"] + "~t")]
        else:
            ids = [h["i"]]
        from shapely.ops import unary_union
        g = unary_union([Polygon(np.asarray(S["objects"][i]["poly"], float)[:, :2]).buffer(0) for i in ids])
        geo.append(g.buffer(PLATE_TOUCH / 2))
    tr = STRtree(geo); par = list(range(len(hs)))
    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, g in enumerate(geo):
        for b in tr.query(g, predicate="intersects"):
            ra, rb = f(a), f(int(b))
            if ra != rb:
                par[ra] = rb
    comp = {}
    for a in range(len(hs)):
        comp.setdefault(f(a), []).append(a)
    out = []
    for mem in comp.values():
        h = dict(max((hs[a] for a in mem), key=lambda x: x["rise"])); h["cells"] = len(mem); h["members"] = [hs[a]["id"] for a in mem][:20]
        out.append(h)
    return out


def detect(S, ctx):
    L = lidar(ctx["key"])
    return steep_plates(S, L) + thin_panels(S, L)


def fix(S, ctx):
    from scipy.spatial import cKDTree
    S = json.loads(json.dumps(S)); L = lidar(ctx["key"]); log = dict(steep_rez=0, steep_removed=0, steep_kept=0, panel_removed=0, panel_logged_frozen=0, items=[])
    hs = steep_ground(S, L); steep_i = {h["i"] for h in hs}
    tv = []
    for i, o in enumerate(S["objects"]):
        if i in steep_i or not W.is_ground_poly(o):
            continue
        Pp = _poly(o)
        if Pp is not None:
            tv.append(Pp)
    T = np.vstack(tv) if tv else np.zeros((0, 3)); kd = cKDTree(T[:, :2]) if len(T) else None
    bs = []                                            # feet of standing solids: a corner something stands on is not moved
    for o in S["objects"]:
        if G.is_flat_poly(o) or str(o.get("kind", "")).lower() == "human":
            continue
        for p in G.prims_of(o, static_only=False):
            V = G.prim_vertices(p); z0 = V[:, 2].min(); B = V[V[:, 2] <= z0 + 0.05]
            bs.append([B[:, 0].mean(), B[:, 1].mean(), z0])
    BS = np.asarray(bs) if bs else np.zeros((0, 3)); kb = cKDTree(BS[:, :2]) if len(BS) else None
    rm = set()
    for h in hs:
        o = S["objects"][h["i"]]; Pp = _poly(o); new = Pp.copy(); src = []
        if W.cat(o) in G.DRIVE_CATS:
            log["steep_kept"] += 1; log["items"].append(dict(id=o["id"], action="kept_drivable", slope0=h["slope"])); continue   # vehicles land on it
        for j, v in enumerate(Pp):
            if kd is not None:
                nn = kd.query_ball_point(v[:2], ATT_XY)
                if nn and np.min(np.abs(T[nn, 2] - v[2])) < ATT_Z:
                    src.append("attached"); continue      # corner shared with a sound slab: a step / ramp connector, moving it opens holes
            if kb is not None:
                nb_ = kb.query_ball_point(v[:2], FOOT_R)
                if nb_ and np.min(np.abs(BS[nb_, 2] - v[2])) < FOOT_Z:
                    src.append("support"); continue      # an entity stands on this corner (moving it -> SUP_FLOAT)
            ref = L.ground_z(v[:2]); tag = "lidar"
            if ref is None and kd is not None:
                for rr in NB_RS:                      # nearest non-steep ground, widening search (6 / 15 / 30 m)
                    idx = kd.query_ball_point(v[:2], rr)
                    if len(idx) >= 3:
                        ref = float(np.median(T[idx, 2])); tag = "nb"; break
            if ref is not None and abs(v[2] - ref) > OUT_TOL:
                new[j, 2] = ref; src.append(tag)      # outlier corner only (the bad anchor); consistent corners are kept
            else:
                src.append("keep")
        sl, zr = plane(new)
        from shapely.geometry import Polygon as _Pg
        if sl > SLOPE_DEG and zr > RISE and any(t in ("lidar", "nb") for t in src) and not any(t in ("attached", "support") for t in src) and _Pg(new[:, :2]).buffer(0).area <= CELL_MAX:
            new[:, 2] = float(np.median(new[:, 2])); src = [t if t != "keep" else "level" for t in src]   # small cell: level it
            sl, zr = plane(new)
        rec = dict(id=o["id"], slope0=h["slope"], rise0=h["rise"], slope1=round(sl, 1), rise1=round(zr, 2), src=src)
        still = sl > SLOPE_DEG and zr > RISE
        if all(t in ("keep", "attached", "support") for t in src):
            rec["action"] = "kept_no_outlier"; log["steep_kept"] += 1; log["items"].append(rec); continue
        o["poly"] = new.tolist(); rec["action"] = "rez_still_steep" if still else ("leveled" if "level" in src else "rez")
        log["steep_rez"] += 1; log["steep_removed"] += int("level" in src)
        o.setdefault("w2_fix", []).append("m_slab_thin D46: vertex z re-read from LiDAR ground / neighbouring ground")
        log["items"].append(rec)
    for h in thin_panels(S, L):
        if ctx.get("only") and not ({"D47", "THIN_PANEL"} & ctx["only"]):      # --only D46: D47 detected / logged, never removed (I1)
            log.setdefault("panel_logged_only", 0); log["panel_logged_only"] += 1; log["items"].append(dict(h, action="logged_not_in_only")); continue
        if ctx.get("frozen"):
            log["panel_logged_frozen"] += 1; log["items"].append(dict(h, action="logged_frozen")); continue
        rm.add(h["i"]); log["panel_removed"] += 1; log["items"].append(dict(h, action="removed"))
    S["objects"] = [o for i, o in enumerate(S["objects"]) if i not in rm]
    return S, log


if __name__ == "__main__":
    W.cli("m_slab_thin", detect, fix)
