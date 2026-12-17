#!/usr/bin/env python
"""m_float_out (W2, FINAL121_v2): things hanging in the air / standing off the ground.  Zero-token, generic.
  D48 FLAT_CYL      a 'cyl' primitive of a non-building, non-vehicle entity whose cross-section is not round (axis ratio > 3), with two dims
                    > 1.0 m and one > 3 m (a wall-sized plate; a 1 m truck wheel drawn as a (d, w, d) cylinder is not one): it renders
                    as a big flat plate.  Seen in FINAL121: lightfix_v24 'extended down to ground' the local z of a horizontal lamp arm whose
                    R maps local z to a horizontal axis -> 10.5 x 2 x 0.13 m plates hanging 4-6 m over the sidewalk (17912 drive f9 [repeat]).
                    fix: that primitive is dropped (the lamp keeps its pole, arm_pole_to_head and head); entity removed if nothing is left.
                    Lamp / pole layer -> also applied on frozen scenes.
  D49 OFF_GROUND    static solid entity (building / wall / tree / pole ...; not mounted fixtures, not ground slabs, not dynamic) whose
                    footprint has < 50 % ground slab under it (the slab union) and its 3 m ring < 75 % -> it hangs over the void at the terrain edge (1019 / 1095 /
                    10203 / 13585 orbit).  fix: a terrain skirt is added under it (physical constraint: a solid stands on ground):
                    region = footprint (+1 m), plus a bridge (convex hull with the nearest ground point) when it does not touch the ground
                    (<= 40 m), minus the existing ground and minus a 6 m corridor (entities whose bottom is > 1.5 m over the nearest
                    ground are skipped: booms / decks, a skirt would only expose them as SUP_FLOAT); pockets that the skirts enclose
                    (new holes of the ground union, not building bases, <= 5000 m2) are filled with terrain at the median nearby ground z around the ego path; vehicles are not skirted; vertex z = entity bottom inside footprint+1 m, on the bridge LiDAR ground (10th pct within 3 m) else linear between the entity
                    bottom and the nearest ground z.  --frozen: detect only (skirts changed the ground outline of frozen 3711: +2 OOB_ROAD/ROAD_HOLE).
                    Isolated island (> 40 m from any ground), not measured, < 5 structure LiDAR points (building / wall / fence) in it:
                    no evidence and nothing to stand on -> logged 'kept_far' (default; FINAL121: 42 such entities are mostly photo skyline
                    towers 100-1200 m out, deleting them empties the drive-view skyline); W2_ISO_REMOVE=1 removes them (not on --frozen).
  CLI: python m_float_out.py --in IN/scene.json --out OUTDIR --key K [--detect-only] [--frozen]"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w2lib as W
from w2lib import G

CYL_RATIO = 3.0; CYL_W = 1.0; CYL_L = 3.0
SHARE = 0.5; RING = 3.0; RING_SHARE = 0.75; FP_BUF = 1.0; BRIDGE_MAX = 40.0; ISO_LIDAR = 5; CORRIDOR = 6.0; HOLE_MAX = 5000.0; SK_TH = 0.3; MIN_AREA = 0.5; MAX_HOVER = 1.5
MOUNT = ("head", "arm", "bracket", "sign", "signal", "traffic light", "traffic_light", "light", "lamp", "canopy", "awning", "billboard",
         "banner", "camera", "advert", "board", "overhang", "luminaire", "roof", "eave", "balcony", "bridge", "deck")
SOLID_SKIP_KINDS = ("dynamic", "human")


def flat_cyls(S):
    out = []
    for i, o in enumerate(S["objects"]):
        c = W.cat(o)
        if "poly" in o or any(t in c for t in ("building", "house", "facade")) or c in G.MOBILE:
            continue                                   # vehicle templates draw wheels as (d, w, d) cylinders -> not plates
        for j, p in enumerate(o.get("parts") or []):
            if p.get("shape") != "cyl" or "size" not in p:
                continue
            s = np.abs(np.asarray(p["size"], float))
            a, b = sorted(s[:2]); mid = sorted(s)[1]
            if b > CYL_W and b > CYL_RATIO * max(a, 1e-3) and mid > CYL_W and s.max() > CYL_L:      # a plate (two dims > 1 m), not a thin bar / arm
                out.append(dict(code="FLAT_CYL", reg="D48", id=o["id"], i=i, part=j, category=c, size=np.round(s, 2).tolist(),
                                xy=np.round(np.asarray(p["center"], float)[:2], 1).tolist()))
    return out


def _mountish(o):
    c = W.cat(o).replace("_", " ")
    return any(t in c for t in MOUNT)


def off_ground(S, GU=None):
    from shapely.ops import unary_union
    GU = W.ground_union(S) if GU is None else GU
    out = []
    for i, o in enumerate(S["objects"]):
        if "poly" in o and G.is_flat_poly(o):
            continue
        if str(o.get("kind", "")).lower() in SOLID_SKIP_KINDS or _mountish(o) or W.cat(o) in G.MOBILE:
            continue                                   # vehicles: their ground is the road layer's job (skirts under them exposed SUP_FLOAT)
        b = o.get("boxes") or []
        if b and not (len(b) == 1 and b[0].get("frame", -1) == -1) and not o.get("parts") and "poly" not in o:
            continue                                   # tracks
        ps = G.prims_of(o, static_only=False)
        if not ps:
            continue
        zb = min(G.prim_zrange(p)[0] for p in ps)
        low = [p for p in ps if G.prim_zrange(p)[0] <= zb + 0.5]      # what touches the ground (trunk, pole foot, building base)
        try:
            F = unary_union([G.footprint(p).buffer(0) for p in low])
        except Exception:
            continue
        if F.is_empty or F.area < 0.01:
            continue
        sh = F.intersection(GU).area / F.area
        if sh >= SHARE:
            continue
        ring = F.buffer(RING).difference(F)
        rs = ring.intersection(GU).area / max(ring.area, 1e-6)
        if rs >= RING_SHARE:
            continue                                   # surrounded by ground: slabs simply stop at the facade (normal)
        out.append(dict(code="OFF_GROUND", reg="D49", id=o["id"], i=i, category=W.cat(o), share=round(sh, 2), area=round(F.area, 1),
                        ring_share=round(rs, 2), bottom_z=round(zb, 2), measured=W.measured_entity(o), xy=[round(F.centroid.x, 1), round(F.centroid.y, 1)]))
    return out


_LC = {}


def lidar(key):
    if key not in _LC:
        _LC[key] = W.Lidar(key)
    return _LC[key]


def detect(S, ctx):
    return flat_cyls(S) + off_ground(S)


def _ground_vertex_tree(S):
    from scipy.spatial import cKDTree
    V = [np.asarray(o["poly"], float) for o in S["objects"] if W.is_ground_poly(o) and np.asarray(o["poly"]).ndim == 2 and np.asarray(o["poly"]).shape[1] >= 3]
    T = np.vstack(V) if V else np.zeros((0, 3))
    return T, (cKDTree(T[:, :2]) if len(T) else None)


def fix(S, ctx):
    from shapely.geometry import Point, Polygon, MultiPolygon
    from shapely.ops import unary_union, nearest_points, triangulate
    S = json.loads(json.dumps(S)); L = lidar(ctx["key"]); log = dict(cyl_parts_removed=0, cyl_entities_removed=0, skirts=0, skirt_area=0.0,
                                                                  skirt_skipped=0, items=[])
    # D48
    rm_ent = set(); drop = {}
    for h in flat_cyls(S):
        drop.setdefault(h["i"], []).append(h["part"])
    for i, js in drop.items():
        o = S["objects"][i]; keep = [p for j, p in enumerate(o["parts"]) if j not in js]
        rec = dict(id=o["id"], category=W.cat(o), parts_dropped=len(js))
        if not keep:
            rm_ent.add(i); rec["action"] = "entity_removed"; log["cyl_entities_removed"] += 1
        else:
            o["parts"] = keep; rec["action"] = "parts_removed"; log["cyl_parts_removed"] += len(js)
            o.setdefault("w2_fix", []).append("m_float_out D48: non-round cylinder (flat plate) part dropped")
        log["items"].append(rec)
    S["objects"] = [o for i, o in enumerate(S["objects"]) if i not in rm_ent]
    # D49 (not on --frozen: the 16 hand-checked scenes keep their ground outline; 3711 got +2 OOB_ROAD / ROAD_HOLE from skirts)
    if ctx.get("frozen"):
        log["skirt_frozen_detect_only"] = len(off_ground(S))
        return S, log
    GU = W.ground_union(S); T, kd = _ground_vertex_tree(S)
    from shapely.geometry import LineString
    cxy = W.cams_xy(S)
    COR = LineString(cxy[:, :2]).buffer(CORRIDOR) if len(cxy) >= 2 else None
    new_objs = []; acc = GU; rm_iso = set(); log["iso_removed"] = 0; log["iso_volume_m3"] = 0.0
    for h in off_ground(S, GU):
        o = S["objects"][h["i"]]; ps = G.prims_of(o, static_only=False)
        zb = min(G.prim_zrange(p)[0] for p in ps)
        low = [p for p in ps if G.prim_zrange(p)[0] <= zb + 0.5]
        F = unary_union([G.footprint(p).buffer(0) for p in low]).buffer(FP_BUF, join_style=2)
        rec = dict(h); rec.pop("i", None)
        reg = F
        q = None; gq = None
        if acc.is_empty:
            rec["action"] = "skip_no_ground"; log["skirt_skipped"] += 1; log["items"].append(rec); continue
        if F.distance(acc) > 1e-6:
            d = F.distance(acc)
            if d > BRIDGE_MAX:
                rec["gap"] = round(d, 1)
                nl = sum(L.count_in(p, "s", 0.5) for p in ps); rec["lidar_struct"] = nl
                if os.environ.get("W2_ISO_REMOVE") == "1" and not h["measured"] and nl < ISO_LIDAR and not ctx.get("frozen"):
                    rm_iso.add(h["i"]); rec["action"] = "removed_isolated"; log["iso_removed"] += 1
                    log["iso_volume_m3"] += float(sum(np.prod(p["s"]) if p["shape"] != "prism" else Polygon(p["poly"][:, :2]).area * (p["up"] + p["down"]) for p in ps))
                else:
                    rec["action"] = "kept_far_lidar" if nl >= ISO_LIDAR else "kept_far"; log["skirt_skipped"] += 1
                log["items"].append(rec); continue
            pa, pb = nearest_points(F, acc); q = np.array([pb.x, pb.y])
            reg = unary_union([F, F.union(Point(*q).buffer(1.5)).convex_hull])
            rec["bridge_m"] = round(d, 1)
        if q is None and kd is not None:
            pa, pb = nearest_points(F.centroid, acc); q = np.array([pb.x, pb.y])
        if kd is not None and q is not None:
            idx = kd.query_ball_point(q, 3.0) or [int(kd.query(q)[1])]
            gq = float(np.median(T[idx, 2]))
        sk = reg.difference(acc.buffer(-0.02))
        if COR is not None:
            sk = sk.difference(COR)                    # the ego drove there: road, not terrain (skirts there tripped ROAD_HOLE)
        sk = sk.simplify(0.1)
        geoms = [g for g in getattr(sk, "geoms", [sk]) if g.geom_type == "Polygon" and g.area >= MIN_AREA]
        if not geoms:
            rec["action"] = "skip_covered"; log["skirt_skipped"] += 1; log["items"].append(rec); continue
        if gq is not None and zb - gq > MAX_HOVER:
            rec["action"] = "skip_hover"; rec["hover_m"] = round(zb - gq, 2); log["skirt_skipped"] += 1; log["items"].append(rec)
            continue                                   # bottom > 1.5 m over the nearest ground: a raised thing (boom, deck), not standing
        n0 = len(new_objs)
        for g in geoms:
            pieces = [g] if not g.interiors else [t for t in triangulate(g) if t.representative_point().within(g)]
            for pc in pieces:
                xy = np.asarray(pc.exterior.coords)[:-1]
                if len(xy) < 3:
                    continue
                if Polygon(xy).exterior.is_ccw is False:
                    xy = xy[::-1]
                z = []
                for v in xy:
                    if Point(*v).distance(F) < 0.05:
                        z.append(zb); continue                 # under / around the footprint: the entity stands on it (no new SUP_FLOAT)
                    lg = L.ground_z(v, r=3.0)
                    if lg is not None:
                        z.append(lg); continue
                    if q is None or gq is None:
                        z.append(zb); continue
                    da = Point(*v).distance(F.buffer(-FP_BUF)) if not F.buffer(-FP_BUF).is_empty else 0.0
                    db = float(np.linalg.norm(v - q)); t = da / max(da + db, 1e-6)
                    z.append((1 - t) * zb + t * gq)
                new_objs.append(dict(id=f"w2sk_{o['id']}_{len(new_objs) - n0}", category="terrain", kind="stuff",
                                     poly=[[float(a), float(b), float(c)] for (a, b), c in zip(xy, z)], thickness=SK_TH,
                                     provenance=dict(extent="m_float_out D49 skirt: footprint of an off-ground solid (+1 m) and bridge to the nearest ground",
                                                     height="LiDAR ground (10th pct, 3 m) else linear entity bottom -> nearest ground", entity=o["id"])))
                log["skirt_area"] += float(pc.area)
        acc = unary_union([acc] + geoms)
        rec["action"] = "skirt"; rec["n_polys"] = len(new_objs) - n0; log["skirts"] += 1; log["items"].append(rec)
    # closing check: skirts / bridges must not enclose new empty pockets (they showed up as new GROUND_HOLE / ROAD_HOLE gates) ->
    # every hole of the new ground union that did not exist before, touches a skirt and is not a building base is filled (terrain,
    # z = median of the ground vertices around it)
    if new_objs:
        from shapely.geometry import Polygon as _P
        SK = unary_union([_P(np.asarray(o["poly"])[:, :2]) for o in new_objs]).buffer(0.05)
        BF = unary_union([G.footprint(p).buffer(0) for o in S["objects"] if W.cat(o) in G.BLD_CATS for p in G.prims_of(o, static_only=False)] or [_P()])
        old_holes = [_P(r) for g in getattr(GU, "geoms", [GU]) if g.geom_type == "Polygon" for r in g.interiors]
        OH = unary_union(old_holes) if old_holes else _P()
        nf = 0
        for g in getattr(acc, "geoms", [acc]):
            if g.geom_type != "Polygon":
                continue
            for r in g.interiors:
                hp = _P(r).buffer(0)
                if hp.area <= 0.05 or hp.area > HOLE_MAX or not hp.buffer(0.1).intersects(SK):
                    continue
                if OH.intersection(hp).area > 0.5 * hp.area or BF.intersection(hp).area > 0.3 * hp.area:
                    continue
                xy = np.asarray(hp.exterior.coords)[:-1]
                if kd is not None:
                    zs = [float(np.median(T[kd.query(v, k=3)[1], 2])) for v in xy]
                else:
                    zs = [0.0] * len(xy)
                zm = float(np.median(zs))
                new_objs.append(dict(id=f"w2hf_{len(new_objs)}", category="terrain", kind="stuff", poly=[[float(a), float(b), zm] for a, b in xy],
                                     thickness=SK_TH, provenance=dict(extent="m_float_out D49: pocket enclosed by a skirt (filled)", height="median of nearby ground vertices")))
                nf += 1
        log["pockets_filled"] = nf
    S["objects"] = [o for i, o in enumerate(S["objects"]) if i not in rm_iso]
    S["objects"].extend(new_objs); log["iso_volume_m3"] = round(log["iso_volume_m3"], 1); log["skirt_area"] = round(log["skirt_area"], 1)
    return S, log


if __name__ == "__main__":
    W.cli("m_float_out", detect, fix)
