#!/usr/bin/env python
"""m_curb_gap (gold merge line): void strips behind a jagged ground edge ("curb sawtooth").
Seen as a row of grey sawtooth triangles at the road / sidewalk edge with sky showing through: the sidewalk TIN (LiDAR alpha shape)
ends in a saw-tooth outer ring and the strip between it and the building facades has no ground at all.

detect (geometry only, no scene ids):
  region  = closing(ground U building/wall footprints, CLOSE_R)      (what a continuous street surface + facades would cover)
  gap     = region - ground - building footprints, within VIS_R of the camera path (visible part only)
  CURB_GAP  = gap components with area >= AMIN that touch ground and are either enclosed or touch a building footprint
              (a strip bounded by ground on one side and facades on the other; open voids at the scene edge are not touched)
  CURB_SAW  = jaggedness of the ground boundary bordering those gaps: boundary length / length after a 1 m opening+closing (report only)
fix:
  each CURB_GAP component -> new flat ground slabs (category = majority of the ground it borders), cut on a 2 m grid so every slab
  is a simple polygon (renderer ear-clip safe).  Vertex z = membrane (harmonic) field pinned to the top of the existing ground on a 1 m ring around the gap
  (physical continuity, no constant).  LiDAR ground (Waymo) is a veto: where it exists and differs > LID_DZ from
  that plane the component is not filled; a piece steeper than 35 deg with > 1 m drop (registry D46 rule) is not built (no slanted plates, D46); the pieces left out of a component must open to its outer edge, otherwise the component is not filled at all (no new enclosed holes, D03) (a real step / drop, not a missing slab).  Only additions; nothing else changes
  (frozen scenes: buildings / walls untouched by construction).
CLI: python m_curb_gap.py --in IN/scene.json --out OUTDIR --key K [--detect-only] [--frozen]
"""
import argparse, json, math, os, sys, time
from collections import Counter
import numpy as np
M = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, M)
import _w1_ground as W
GCD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks'); sys.path.insert(0, GCD)
F16D = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix'); sys.path.insert(0, F16D)
CLOSE_R = float(os.environ.get("CURB_CLOSE_R", 6.0)); VIS_R = 40.0; AMIN = 1.0; NEIGH_R = 3.0; LID_DZ = 0.5; GRID = 2.0; TOUCH = 0.3; STEEP_DEG = 35.0; STEEP_DROP = 1.0; ZRES = 0.5
BLD_TOK = ("building", "house", "wall", "facade")


def footprints(objs):
    import gclib as G
    from shapely.ops import unary_union
    fp = []
    for o in objs:
        c = str(o.get("category", "")).lower()
        if not any(t in c for t in BLD_TOK) or W.is_ground(o):
            continue
        for p in G.prims_of(o):
            try:
                g = G.footprint(p)
                if g.is_valid and g.area > 0.05:
                    fp.append(g)
            except Exception:
                pass
    return unary_union(fp) if fp else None


def ground_union(objs):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    gs = []; verts = []; cats = []
    for o in objs:
        overlay = (o.get("kind") == "stuff" and "poly" in o and not o.get("height")
                   and str(o.get("category", "")).lower() in W.OVERLAY_CATS)
        if not W.is_ground(o) and not overlay:
            continue
        P = W.poly3(o)
        if overlay:                     # curb / crosswalk strips are occupied too (a fill over them pokes above the curb top, D73)
            g = Polygon(P[:, :2]); g = g if g.is_valid else g.buffer(0)
            if g.area > 1e-3:
                gs.append(g)
            continue
        g = Polygon(P[:, :2])
        if not g.is_valid:
            g = g.buffer(0)
        if g.area > 1e-3:
            gs.append(g)
        verts.append(P); cats += [o["category"]] * len(P)
    V = np.concatenate(verts) if verts else np.zeros((0, 3))
    try:
        U = unary_union(gs)
    except Exception:                    # GEOS topology error on near-degenerate strips -> snap to 1 mm grid and retry
        import shapely
        U = unary_union([shapely.set_precision(g, 1e-3) for g in gs])
    return U, V, np.array(cats)


def cam_path(S):
    from shapely.geometry import LineString, Point
    xy = [(f["c2w"][0][3], f["c2w"][1][3]) for f in S["frames"]]
    return LineString(xy) if len(xy) > 1 else Point(xy[0])


def polys(g):
    if g.is_empty:
        return []
    return [g] if g.geom_type == "Polygon" else [q for q in getattr(g, "geoms", []) if q.geom_type == "Polygon"]


def analyse(S):
    from shapely.ops import unary_union
    from scipy.spatial import cKDTree
    objs = S["objects"]; Gu, V, C = ground_union(objs); Bu = footprints(objs)
    occ = unary_union([Gu, Bu]) if Bu is not None else Gu
    region = occ.buffer(CLOSE_R, join_style=2).buffer(-CLOSE_R, join_style=2)
    vis = cam_path(S).buffer(VIS_R)
    gap = region.difference(occ).intersection(vis)
    kd = cKDTree(V[:, :2]) if len(V) else None
    comps = []
    for q in polys(gap):
        q = q.buffer(-0.05).buffer(0.05)            # drop hairline slivers of the boolean ops
        for r in polys(q):
            if r.area < AMIN:
                continue
            rb = r.exterior.buffer(TOUCH)
            tg = rb.intersection(Gu).area
            tb = rb.intersection(Bu).area if Bu is not None else 0.0
            if tg <= 0.05:
                continue
            enclosed = r.buffer(TOUCH).difference(occ.buffer(TOUCH * 0.5)).difference(r).area < 0.02 * r.area + 0.05
            if not (enclosed or tb > 0.05):
                continue
            c = dict(poly=r, area=r.area, touch_bld=tb > 0.05, enclosed=bool(enclosed))
            nb = r.buffer(1.0).intersection(Gu)
            nb = nb.buffer(0) if not nb.is_empty else nb
            if not nb.is_empty and nb.area > 0:
                sm = nb.buffer(1.0).buffer(-2.0).buffer(1.0)
                win = r.buffer(1.0)
                L0 = nb.boundary.intersection(win).length
                L1 = sm.boundary.intersection(win).length if not sm.is_empty else 0.0
                c["saw"] = round(L0 / L1, 2) if L1 > 0.5 else None
            comps.append(c)
    return comps, Gu, V, C, kd


def plane_z(V, kd, xy, r=NEIGH_R):
    if kd is None:
        return None
    idx = kd.query_ball_point(xy, r)
    if len(idx) < 3:
        d, idx = kd.query(xy, k=min(8, len(V)))
        idx = list(np.atleast_1d(idx))
    P = V[idx]
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    try:
        sol, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
        z = float(sol[0] * xy[0] + sol[1] * xy[1] + sol[2])
    except Exception:
        z = float(np.median(P[:, 2]))
    return float(min(max(z, P[:, 2].min()), P[:, 2].max()))   # never beyond the bordering ground's own range


def steep(xy, z, max_deg=STEEP_DEG):
    """plane through the piece's vertices steeper than max_deg, or a vertex drop > STEEP_DROP within the piece."""
    P = np.c_[np.asarray(xy, float), np.asarray(z, float)]
    if np.ptp(P[:, 2]) <= STEEP_DROP:
        return False
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    sol, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    return math.degrees(math.atan(math.hypot(sol[0], sol[1]))) > max_deg     # same rule as registry D46 (> 35 deg and > 1 m)


def simple_pieces(g, x0, y0, size, depth=0):
    """polygons of g inside the cell; a piece with an island (interior ring) is split into quarter cells (<= 3 levels) so every
    returned slab is a simple polygon the renderer can ear-clip."""
    from shapely.geometry import box
    out = []
    for p in polys(g):
        if not len(p.interiors) or depth >= 3:
            out.append(p); continue
        h = size / 2
        for dx in (0, h):
            for dy in (0, h):
                out += simple_pieces(p.intersection(box(x0 + dx, y0 + dy, x0 + dx + h, y0 + dy + h)), x0 + dx, y0 + dy, h, depth + 1)
    return out


def zfield(r, top, Gu, res=ZRES):
    """harmonic (membrane) z over the gap, pinned to the top of the existing ground on a 1 m ring around it -> continuous with the
    bordering slabs, no constant.  Returns f(xy) or None."""
    from shapely import contains_xy
    x0, y0, x1, y1 = r.bounds; x0 -= 1.5; y0 -= 1.5; x1 += 1.5; y1 += 1.5
    gx = np.arange(x0, x1 + res, res); gy = np.arange(y0, y1 + res, res); X, Y = np.meshgrid(gx, gy)
    XY = np.c_[X.ravel(), Y.ravel()]
    inside = contains_xy(r.buffer(res), XY[:, 0], XY[:, 1]).reshape(X.shape)
    ring = contains_xy(r.buffer(1.0).difference(r), XY[:, 0], XY[:, 1]).reshape(X.shape)
    zt = top(XY).reshape(X.shape)
    known = ring & np.isfinite(zt) & ~inside
    if known.sum() < 3:
        return None
    val = np.where(known, zt, np.nanmedian(zt[known]))
    Z = W.membrane(known, val, inside & ~known)
    return lambda xy: W.bilinear(Z, x0, y0, res, np.atleast_2d(xy))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--frozen", action="store_true"); ap.add_argument("--detect-only", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    S = W.load(a.inp); comps, Gu, V, C, kd = analyse(S)
    det = dict(CURB_GAP=len(comps), CURB_GAP_AREA=round(sum(c["area"] for c in comps), 1),
               CURB_SAW_MAX=max([c.get("saw") or 0 for c in comps] + [0]))
    if a.detect_only:
        print(json.dumps(dict(key=a.key, **det))); return
    W.save_guard(a.out)
    from shapely.geometry import box
    import f16_ground as FG
    lg = FG.LidarGround(a.key)
    top = W.top_sampler([o for o in S["objects"] if W.is_ground(o)], res=0.25)
    log = dict(module="m_curb_gap", key=a.key, inp=a.inp, detect=det, filled=[], vetoed=[])
    add = []
    for ci, c in enumerate(comps):
        r = c["poly"]
        bidx = set()
        for x, y in list(r.exterior.coords):
            bidx.update(kd.query_ball_point((x, y), 1.0))
        if not bidx:
            log["vetoed"].append(dict(i=ci, area=round(r.area, 2), why="no bordering ground vertex")); continue
        cat = Counter(C[sorted(bidx)]).most_common(1)[0][0]
        veto = None
        if lg.kd is not None:
            pc = r.representative_point()
            for p in [(pc.x, pc.y)] + [tuple(p) for p in list(r.exterior.coords)[::5]]:
                zl = lg.lg(p, r=1.5); zp = plane_z(V, kd, p)
                if zl is not None and zp is not None and abs(zl - zp) > LID_DZ:
                    veto = "lidar dz %.2f" % (zl - zp); break
        if veto:
            log["vetoed"].append(dict(i=ci, area=round(r.area, 2), why=veto)); continue
        x0, y0, x1, y1 = r.bounds; pieces = []; nsteep = 0; nfail = 0
        zf = zfield(r, top, Gu)
        if zf is None:
            log["vetoed"].append(dict(i=ci, area=round(r.area, 2), why="no bordering ground top")); continue
        for gx in np.arange(math.floor(x0 / GRID) * GRID, x1, GRID):
            for gy in np.arange(math.floor(y0 / GRID) * GRID, y1, GRID):
                for pp in simple_pieces(r.intersection(box(gx, gy, gx + GRID, gy + GRID)), gx, gy, GRID):
                    if pp.area < 0.02:
                        continue
                    if len(pp.interiors):
                        nfail += 1; continue
                    xy = W.ring_xy(pp.simplify(0.02))
                    z = list(zf(np.asarray(xy, float)))
                    if steep(xy, z):
                        nsteep += 1; continue                                          # never build a slanted plate (D46)
                    pl = W.valid_ring(xy, z)
                    if pl is None:
                        nfail += pp.area >= 0.25; continue
                    pieces.append(dict(id=f"curbgap_{ci:03d}_{len(pieces):03d}", category=cat, kind="stuff", poly=pl, thickness=0.1,
                                       inferred=True, provenance=dict(layer="m_curb_gap",
                                       rule="void strip between jagged ground edge and facades / enclosed void",
                                       extent="closing(ground U building footprints, %.1f m) - ground - buildings" % CLOSE_R,
                                       height="membrane z pinned to bordering ground top (1 m ring)")))
        if (nsteep or nfail) and pieces:   # partial fill allowed only if what is left out opens to the gap's outer edge (no new enclosed hole, D03)
            from shapely.geometry import Polygon as _P
            from shapely.ops import unary_union as _U
            left = r.difference(_U([_P([q[:2] for q in pc["poly"]]).buffer(0.01) for pc in pieces]))
            if all(h.area < 0.25 or h.intersects(r.exterior.buffer(0.05)) for h in polys(left)):
                nsteep = nfail = 0
        if nsteep or nfail:          # otherwise all-or-nothing: a partly filled gap would leave new enclosed holes (D03)
            log["vetoed"].append(dict(i=ci, area=round(r.area, 2), why=f"partial fill (steep {nsteep}, fail {nfail})")); continue
        add += pieces
        log["filled"].append(dict(i=ci, area=round(r.area, 2), cat=cat, pieces=len(pieces), steep_dropped=nsteep, touch_bld=c["touch_bld"], enclosed=c["enclosed"], saw=c.get("saw")))
    S["objects"] += add
    log["n_added"] = len(add); log["secs"] = round(time.time() - t0, 1)
    json.dump(S, open(f"{a.out}/scene.json.tmp", "w")); os.replace(f"{a.out}/scene.json.tmp", f"{a.out}/scene.json")
    json.dump(log, open(f"{a.out}/m_curb_gap_log.json", "w"), indent=1)
    print(json.dumps(dict(key=a.key, **det, filled=len(log["filled"]), vetoed=len(log["vetoed"]), added=len(add), secs=log["secs"])))


if __name__ == "__main__":
    main()
