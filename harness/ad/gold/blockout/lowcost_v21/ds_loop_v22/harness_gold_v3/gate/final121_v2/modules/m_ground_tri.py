#!/usr/bin/env python
"""FINAL121_v2 W1 module m_ground_tri: ground slabs whose renderer triangulation draws fans / slivers.

Renderer fact (common/scripts/gpu_render.py slab_mesh/_earclip): a flat poly slab's top is the ear-clipping of its own boundary
vertices, with each vertex's own z; nothing inside.  So
  (a) a self-intersecting / back-tracking ring (shapely invalid) makes ear clipping stall -> the rest is drawn as a triangle FAN;
  (b) a large non-planar ring (ground_fill pieces: 50-300 boundary vertices, z range up to 4 m) is clipped into long thin
      triangles spanning the polygon, each a different tilted plane -> radial fan / sliver shading, interior z unrelated to anything.
detect: per ground slab (terrain/road/sidewalk/... flat poly), hits of kind  invalid | fan_fallback | sliver_fan
        (sliver_fan = >= 3 cap triangles with longest edge >= 6 m whose normals spread > 2 deg, polygon z range >= 0.3 m).
fix:    hit slab -> region = make_valid(ring) (polygonal parts only) -> cut on the 2 m lattice (same lattice as the f16 H apron);
        per-vertex z = the original boundary z where the vertex lies on the old boundary (seams to neighbours unchanged), otherwise a
        membrane (harmonic) surface spanned by the boundary (1 m raster, Laplace, Dirichlet = boundary z).  The whole slab is replaced
        by its pieces (ids <id>~t<i>_<j>, same category / thickness / provenance + w1 note); the union of the pieces = the valid region.
CLI: python m_ground_tri.py --in IN/scene.json --out OUTDIR --key K [--detect-only] [--frozen]
"""
import argparse, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _w1_ground as W

CLAMP = 0.02; SPREAD_MEAS = 4.0; CELL = 2.0; MRES = 1.0; LONG = 6.0; SPREAD_DEG = 2.0; ZR_MIN = 0.3; ON_EDGE = 0.05


def _normals(P, tris):
    a, b, c = P[[t[0] for t in tris]], P[[t[1] for t in tris]], P[[t[2] for t in tris]]
    n = np.cross(b - a, c - a); L = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(L, 1e-12); n *= np.sign(n[:, 2:3] + 1e-12)
    e = np.max(np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)]), 0)
    return n, e, L[:, 0] / 2


def classify(o):
    from shapely.geometry import Polygon
    P = W.poly3(o)
    if len(P) < 3:
        return None
    xy = P[:, :2]; pg = Polygon(xy)
    if not pg.is_valid:
        return "invalid"
    tris, fb = W.earclip(xy)
    if fb and pg.convex_hull.area > pg.area * 1.001 + 1e-3:     # a fan of a convex ring is a correct triangulation
        return "fan_fallback"
    if len(P) >= 8 and P[:, 2].max() - P[:, 2].min() >= ZR_MIN and tris:
        n, e, A = _normals(P, tris)
        m = (e >= LONG) & (A > 1e-4)
        if m.sum() >= 3:
            nm = n[m]; mean = nm.mean(0); mean /= np.linalg.norm(mean)
            ang = np.degrees(np.arccos(np.clip(nm @ mean, -1, 1)))
            if ang.max() > SPREAD_DEG and o.get("category") == "terrain":    # measured road / sidewalk: long cap triangles of a
                                                                             # gently sloped surface render smooth -- re-tiling them
                                                                             # into membrane quads shows facets in the drive view
                return "sliver_fan"
    return None


def detect(scene, ctx=None):
    hits = []
    for o in scene["objects"]:
        if not W.is_ground(o):
            continue
        k = classify(o)
        if k:
            P = W.poly3(o)
            hits.append(dict(id=o["id"], kind=k, category=o["category"], n_vert=len(P), zr=round(float(np.ptp(P[:, 2])), 2),
                             xy=[round(float(v), 1) for v in P[:, :2].mean(0)]))
    return hits


def _region(P):
    from shapely.geometry import Polygon
    from shapely.validation import make_valid
    from shapely.ops import unary_union
    g = make_valid(Polygon(P[:, :2]))
    parts = [g] if g.geom_type == "Polygon" else [x for x in getattr(g, "geoms", []) if x.geom_type in ("Polygon", "MultiPolygon")]
    return unary_union(parts) if parts else None


def retile(o, top=None):
    """o -> list of piece objects (or [] when nothing polygonal is left: then the slab had no area and is dropped whole)."""
    import shapely
    P = W.poly3(o); reg = _region(P)
    if reg is None or reg.is_empty or reg.area < 1e-3:
        return []
    bz = W.BoundaryZ(P)
    x0, y0, x1, y1 = reg.bounds; x0 -= 2 * MRES; y0 -= 2 * MRES
    nx = int(math.ceil((x1 + 2 * MRES - x0) / MRES)) + 1; ny = int(math.ceil((y1 + 2 * MRES - y0) / MRES)) + 1
    gx, gy = np.meshgrid(x0 + np.arange(nx) * MRES, y0 + np.arange(ny) * MRES)
    nodes = np.c_[gx.ravel(), gy.ravel()]
    inside = shapely.contains_xy(reg, nodes[:, 0], nodes[:, 1]).reshape(ny, nx)
    zb, db = bz(nodes); zb = zb.reshape(ny, nx); db = db.reshape(ny, nx)
    free = inside & (db > 0.5 * MRES)
    known = ~free
    Z = W.membrane(known, zb, free)
    out = []
    for i, j, kp, q in W.lattice_pieces(reg, CELL):
        xy = W.ring_xy(q)
        zb_, d_ = bz(xy); zm = W.bilinear(Z, x0, y0, MRES, xy)
        z = np.where(d_ <= ON_EDGE, zb_, zm)
        if top is not None and o.get("category") == "terrain":   # fill terrain: existing ground wins where both (2 cm under its top);
                                                                   # measured road / sidewalk keep their own heights (no dents)
            zt = top(xy); lo = np.isfinite(zt) & (z > zt - CLAMP); z = np.where(lo, zt - CLAMP, z)
        prov = o.get("provenance")
        prov = dict(prov) if isinstance(prov, dict) else {"orig": prov}
        prov["w1_tri"] = "m_ground_tri: re-tiled on the 2 m lattice (renderer drew fan/sliver triangles); boundary z kept, interior = membrane"
        n = {k: v for k, v in o.items() if k not in ("id", "poly", "provenance")}
        pl = W.valid_ring(xy, z)
        if not __import__('gm_rings').ring_ok(pl, q):                          # GM (gm_rings): cover by triangles instead of dropping (holes)
            import gm_rings as GRG
            def zf(xy_, o=o):
                zb2, d2 = bz(xy_); zm2 = W.bilinear(Z, x0, y0, MRES, xy_); z2 = np.where(d2 <= ON_EDGE, zb2, zm2)
                if top is not None and o.get("category") == "terrain":
                    zt2 = top(xy_); lo2 = np.isfinite(zt2) & (z2 > zt2 - CLAMP); z2 = np.where(lo2, zt2 - CLAMP, z2)
                return z2
            pls, _nt = GRG.cover_rings(q, zf)
            for r_, pl_ in enumerate(pls):
                n2 = {k: v for k, v in o.items() if k not in ("id", "poly", "provenance")}
                n2.update(id=f"{o['id']}~t{i}_{j}" + (f"_{kp}" if kp else "") + f"g{r_}", poly=pl_, provenance=prov); out.append(n2)
            continue
        n.update(id=f"{o['id']}~t{i}_{j}" + (f"_{kp}" if kp else ""), poly=pl, provenance=prov)
        out.append(n)
    return out


def fix(scene, ctx=None):
    t0 = time.time(); hits = detect(scene, ctx); hid = {h["id"]: h for h in hits}
    objs = []; log = dict(hits=len(hits), by_kind={}, replaced=0, pieces=0, dropped_empty=0, area_before=0.0, area_after=0.0)
    from shapely.geometry import Polygon
    H, lat = W.lattice_cells(scene); lat = set(lat)
    top = W.top_sampler([o for k, o in enumerate(scene["objects"]) if W.is_ground(o) and o["id"] not in hid and k not in lat])
    for o in scene["objects"]:
        if o["id"] not in hid:
            objs.append(o); continue
        k = hid[o["id"]]["kind"]; log["by_kind"][k] = log["by_kind"].get(k, 0) + 1
        ps = retile(o, top)
        log["area_before"] += Polygon(W.poly3(o)[:, :2]).buffer(0).area
        if not ps:
            log["dropped_empty"] += 1; continue
        log["replaced"] += 1; log["pieces"] += len(ps)
        log["area_after"] += sum(Polygon(np.asarray(p["poly"])[:, :2]).area for p in ps)
        objs += ps
    scene = dict(scene, objects=objs)
    log["after_hits"] = len(detect(scene, ctx)); log["secs"] = round(time.time() - t0, 1)
    log["area_before"] = round(log["area_before"], 1); log["area_after"] = round(log["area_after"], 1)
    return scene, log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--detect-only", action="store_true"); ap.add_argument("--frozen", action="store_true")
    a = ap.parse_args(); sc = W.load(a.inp)
    if a.detect_only:
        h = detect(sc); kinds = {}
        for x in h:
            kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
        print(json.dumps(dict(key=a.key, module="m_ground_tri", n=len(h), by_kind=kinds))); return
    W.save_guard(a.out)
    sc2, log = fix(sc)          # frozen scenes: ground only, buildings untouched by construction
    log.update(key=a.key, module="m_ground_tri", inp=a.inp, frozen=a.frozen)
    json.dump(sc2, open(os.path.join(a.out, "scene.json"), "w"))
    json.dump(log, open(os.path.join(a.out, "m_ground_tri_log.json"), "w"), indent=1)
    print(json.dumps({k: log[k] for k in ("key", "hits", "by_kind", "replaced", "pieces", "after_hits", "secs")}))


if __name__ == "__main__":
    main()
