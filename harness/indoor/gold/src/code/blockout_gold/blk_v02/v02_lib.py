"""v2b blockout standard v0.2 (docs/spec/BLOCKOUT_SPEC_v0.2.md): machine format, template library, compiler, validator.

The spec fixes the rules but not a JSON layout; this module is the concrete, versioned layout used by the teacher v0.2
runs ("v2b-blockout-0.2", template library "tmpl-0.2a", classes "classes-0.2"). FORMAT.md (kit/) documents it for
the annotator; this file is the authority.

  compile_scene(sc)               -> Compiled: per-entity world primitives (static once, dynamic per frame)
  validate(sc, ctx)               -> {"hard": [...], "warn": [...], "stats": {...}}   hard = spec §5.1 failures
  Compiled.prims_at(f)            -> list of Prim (world) for frame f (static + dynamic)

Primitive shapes (world): box | cyl | tray | cup | cone | ell (prim_shapes.py semantics: envelope box {center,size,R}
plus axis / t / floor), prism (planar polygon with holes extruded along -w), mesh (triangles, zero thickness),
tube (polyline of thin cylinders). Geometry is deterministic: one scene.json -> one set of triangles.
"""
import copy, json, math
import numpy as np

FORMAT = "v2b-blockout-0.2"
TEMPLATE_LIB = "tmpl-0.2a"
CLASSES_VERSION = "classes-0.2"

# ------------------------------------------------------------------ §3 classes-0.2 (71 classes, 9 groups)
CLASS_GROUPS = {
    "structure": ["building", "wall", "floor", "ceiling", "door", "window", "stairs", "fence", "railing", "other_structure"],
    "surface": ["ground", "road", "sidewalk", "curb", "road_marking", "crosswalk", "terrain", "rock", "water"],
    "vegetation": ["tree", "shrub", "hedge", "vegetation", "potted_plant"],
    "street": ["pole", "street_light", "traffic_sign", "traffic_light", "bollard", "traffic_cone", "barrier", "shelter",
               "bike_rack", "overhead_cable"],
    "vehicle": ["vehicle", "car", "truck", "bus", "trailer", "bicycle", "motorcycle", "boat", "other_vehicle"],
    "agent": ["person", "rider_vehicle", "animal"],
    "furniture": ["table", "seat", "sofa", "bed", "cabinet", "shelf", "counter", "sink"],
    "small": ["bottle", "cup", "bowl", "container", "book", "bag", "textile", "cushion", "appliance", "display", "lamp",
              "fixture", "decor"],
    "reserved": ["other_object", "unknown_object", "clutter", "sky"],
}
CLASSES = [c for g in CLASS_GROUPS.values() for c in g]
assert len(CLASSES) == 71 and len(set(CLASSES)) == 71
GROUP_OF = {c: g for g, cs in CLASS_GROUPS.items() for c in cs}
SOURCE_KINDS = ("annotation", "observed", "fitted", "inferred", "prior", "unknown")
VEHICLES = ("vehicle", "car", "truck", "bus", "trailer", "bicycle", "motorcycle", "other_vehicle")
GROUND_SURF = ("ground", "road", "sidewalk", "terrain", "water", "floor", "crosswalk")
# classes whose solid parts may not fill another entity's reserved-empty space (§4.2 / §5.1 "structural filling")
STRUCTURAL_FILL = ("wall", "building", "cabinet", "counter", "shelf", "other_structure", "stairs", "fence", "railing",
                   "ceiling", "bed", "sofa", "appliance")
# classes that stand on a support surface (§5.1 grounding) unless mounted_on / hanging
GROUNDED = ("table", "seat", "sofa", "bed", "cabinet", "shelf", "counter", "car", "truck", "bus", "trailer", "vehicle",
            "other_vehicle", "bicycle", "motorcycle", "pole", "street_light", "traffic_sign", "traffic_light", "bollard",
            "traffic_cone", "barrier", "shelter", "bike_rack", "tree", "shrub", "hedge", "potted_plant", "building",
            "fence", "railing", "stairs", "rock", "person", "animal")
ENUMS = {
    "presence": ("present", "absent", "unknown"),
    "visibility": ("visible", "occluded", "out_of_view", "truncated"),
    "missing": ("not_annotated", "occluded", "fit_failed", "not_observed"),
    "scope": ("full", "observed_only", "partial"),
    "render_status": ("rendered", "omitted"),
    "motion": ("S", "R", "H"),
    "layer": ("structure", "object"),
    "scale_mode": ("metric", "relative"),
}
SHAPES = ("box", "cyl", "tray", "cup", "cone", "ell", "slab_cutout")
GEOMS = ("extruded_polygon", "slab_chain", "swept_profile", "wall", "opening", "extrusion", "surface_patch", "decal",
         "polyline_tube")

# ------------------------------------------------------------------ §4.1 template library tmpl-0.2a
# roles: {role: (allowed shapes, max count or None = any, solid)}; at most 8 roles per template (§4.1).
# zones: reserved-empty-space kinds checked by the assembly check (§4.2): under_top(role), basin(role), cells, passage, under_roof
# gen: procedural default parts from the envelope when an entity gives no parts (box-only / far / degraded): those
#      parameters are prior and must be marked so in provenance.
B, C, BC, ALLS = ("box",), ("cyl",), ("box", "cyl"), ("box", "cyl", "tray", "cup", "cone", "ell")


def _t(classes, roles=None, geom=None, variants=None, zones=(), gen=None, motion=("S",), note=""):
    return dict(classes=list(classes), roles=roles or {}, geom=list(geom or []), variants=list(variants or []),
                zones=list(zones), gen=gen, motion=list(motion), note=note)


TEMPLATES = {
    # --- structure layer (geometry types as in labels/<ds>/_structure/*/structure.json)
    "wall": _t(["wall"], geom=["wall", "extruded_polygon"], note="one real wall segment; openings as holes"),
    "floor_slab": _t(["floor"], geom=["extruded_polygon", "surface_patch"]),
    "ceiling_slab": _t(["ceiling"], geom=["extruded_polygon", "surface_patch"]),
    "surface_region": _t(["ground", "road", "sidewalk", "terrain", "water", "crosswalk"], geom=["extruded_polygon", "slab_chain", "surface_patch"],
                         note="one connected region per class and surface layer; holes allowed; never a grid of tiles"),
    "curb_sweep": _t(["curb"], geom=["swept_profile"]),
    "decal": _t(["road_marking", "crosswalk"], geom=["decal"], note="flat ground pattern, not in depth acceptance"),
    "building_extrusion": _t(["building"], geom=["extrusion"], note="footprint extrusion, segments for wings"),
    "facade_plane": _t(["building", "wall"], geom=["extruded_polygon"], note="only the observed facade"),
    "opening": _t(["door", "window"], roles={"leaf": (B, 2, True), "frame": (B, 4, True), "glass": (B, 4, True)},
                  geom=["opening"], variants=["open_passage", "door_leaf", "window_glass", "frame_only"], zones=["passage"]),
    "glass_panel": _t(["other_structure", "window", "decor", "door"], roles={"pane": (B, None, True), "frame": (B, 8, True)},
                      note="glass partition / mirror / glass door: see_through + blocks_motion required"),
    "railing": _t(["railing", "fence", "barrier", "bike_rack"], roles={"post": (BC, None, True), "rail": (BC, None, True),
                  "baluster": (BC, None, True), "panel": (B, None, True)}, variants=["bars", "panel_simplified"]),
    "stairs": _t(["stairs"], roles={"tread": (B, None, True), "riser": (B, None, True), "stringer": (B, 4, True),
                 "landing": (B, 4, True)}, variants=["open_under", "solid_under", "unknown_under"]),
    "ramp": _t(["stairs", "other_structure", "ground"], roles={"slope": (B, 4, True)}),
    "terrain_patch": _t(["terrain", "ground", "rock", "water"], geom=["surface_patch"]),
    "rock": _t(["rock"], roles={"body": (("ell", "box"), 1, True)}),
    "water_plane": _t(["water"], geom=["extruded_polygon"]),
    "column": _t(["other_structure"], roles={"shaft": (BC, 1, True), "base": (BC, 1, True), "capital": (BC, 1, True)}),
    # --- vegetation
    "tree": _t(["tree"], roles={"trunk": (C, 1, True), "crown": (("ell", "cone", "cyl", "box"), 3, False)}, gen="tree"),
    "vegetation_mass": _t(["vegetation", "shrub", "hedge"], roles={"mass": (("ell", "box", "cyl", "cone"), 3, False)}),
    "hedge": _t(["hedge", "shrub", "vegetation"], geom=["extrusion"], note="boundary extrusion"),
    "potted_plant": _t(["potted_plant"], roles={"pot": (("cup", "cyl", "box"), 1, True), "foliage": (("ell", "cone", "cyl"), 3, False)}),
    # --- street furniture
    "pole": _t(["pole", "bollard", "street_light", "traffic_sign", "traffic_light"], roles={"pole": (BC, 1, True)}, gen="pole"),
    "pole_assembly": _t(["street_light", "traffic_sign", "traffic_light", "pole"], roles={
        "pole": (BC, 2, True), "arm": (BC, None, True), "lamp_head": (("box", "ell", "cyl"), None, True),
        "sign_board": (BC, None, True), "signal_head": (B, None, True), "base": (BC, 1, True), "bracket": (B, None, True)},
        gen="pole_assembly", note="shared-pole facility; group several entities with assembly_id + mounted_on"),
    "cone": _t(["traffic_cone"], roles={"body": (("cone", "cyl"), 1, True), "base": (BC, 1, True)}, gen="cone"),
    "shelter": _t(["shelter"], roles={"roof": (B, 2, True), "post": (BC, None, True), "wall_panel": (B, None, True),
                  "bench": (B, 2, True)}, zones=["under_roof"]),
    "cable": _t(["overhead_cable"], geom=["polyline_tube"]),
    # --- vehicles (R motion allowed: parts in the object frame)
    "car": _t(["car", "vehicle", "other_vehicle"], roles={"body": (B, 1, True), "cabin": (B, 1, True), "wheel": (C, 6, True)},
              variants=["full", "body_cabin", "box"], gen="car", motion=("S", "R")),
    "truck": _t(["truck", "trailer", "bus", "vehicle", "other_vehicle"], roles={"cab": (B, 1, True), "cargo": (B, 2, True), "wheel": (C, 16, True)},
                variants=["full", "box"], gen="truck", motion=("S", "R")),
    "bus": _t(["bus"], roles={"body": (B, 1, True), "wheel": (C, 8, True)}, variants=["full", "box"], gen="bus", motion=("S", "R")),
    "two_wheeler": _t(["bicycle", "motorcycle"], roles={"wheel": (C, 2, True), "frame": (BC, 8, True), "fork": (BC, 2, True),
                      "handlebar": (BC, 1, True), "seat": (B, 1, True), "crank": (BC, 3, True), "body": (B, 2, True)},
                      variants=["full", "box"], gen="two_wheeler", motion=("S", "R"), note="registered 12-part bicycle fits here"),
    "boat": _t(["boat"], roles={"hull": (B, 1, True), "cabin": (B, 2, True)}, motion=("S", "R")),
    # --- agents
    "person_mannequin": _t(["person", "rider_vehicle"], gen="mannequin", motion=("S", "R"),
                           note="box-only person: authoritative geometry = OBB track; rendered as a static neutral mannequin, synthetic_glyph"),
    "person_skeleton": _t(["person"], motion=("H",), note="joints per frame; frames without joints fall back to the envelope"),
    "animal": _t(["animal"], roles={"body": (("box", "ell"), 1, True), "head": (("box", "ell"), 1, True), "leg": (BC, 4, True)},
                 motion=("S", "R")),
    # --- furniture (§4 table / chair / cabinet rows)
    "table": _t(["table", "counter"], roles={"top": (("box", "cyl", "slab_cutout"), 1, True), "leg": (BC, 8, True),
                "apron": (B, 4, True), "stretcher": (BC, 4, True), "column": (BC, 1, True), "base": (("box", "cyl"), 1, True),
                "side_panel": (B, 4, True)}, variants=["legs", "pedestal", "panel"], zones=["under_top:top"]),
    "seat": _t(["seat"], roles={"seat": (("box", "cyl"), 1, True), "back": (B, 1, True), "back_slat": (BC, 8, True),
               "leg": (BC, 6, True), "arm": (B, 2, True), "base": (("box", "cyl"), 1, True), "column": (BC, 1, True),
               "stretcher": (BC, 6, True)}, variants=["legs", "pedestal", "solid", "stool"], zones=["under_top:seat"],
               note="back_style (rail / slats / panel) goes into params"),
    "sofa": _t(["sofa", "seat"], roles={"base": (B, 1, True), "back": (B, 2, True), "arm": (B, 2, True), "cushion": (B, 6, True),
               "leg": (BC, 6, True)}),
    "bed": _t(["bed"], roles={"frame": (B, 1, True), "mattress": (B, 1, True), "headboard": (B, 1, True),
              "footboard": (B, 1, True), "leg": (BC, 6, True)}),
    "cabinet_closed": _t(["cabinet", "counter", "appliance", "shelf"], roles={"body": (B, 1, True)}, variants=["closed"]),
    "cabinet_open": _t(["cabinet", "shelf", "counter"], roles={"side": (B, 4, True), "top": (B, 1, True), "bottom": (B, 1, True),
                       "back": (B, 1, True), "shelf": (B, None, True), "door": (B, 4, True), "drawer": (("tray", "box"), None, True),
                       "divider": (B, None, True)}, variants=["open", "doors_open", "drawers_open"], zones=["cells"]),
    "shelf_open": _t(["shelf"], roles={"side": (B, 4, True), "post": (BC, 8, True), "shelf": (B, None, True), "back": (B, 1, True),
                     "base": (B, 1, True), "brace": (BC, 4, True)}, zones=["cells"]),
    "counter": _t(["counter", "cabinet"], roles={"body": (B, 4, True), "top": (("box", "slab_cutout"), 2, True), "kick": (B, 2, True)},
                  note="countertop with sink opening: top shape slab_cutout"),
    "sink": _t(["sink"], roles={"basin": (("tray", "cup"), 2, True), "rim": (B, 1, True), "pedestal": (BC, 1, True),
               "faucet": (BC, 2, True)}, zones=["basin:basin"]),
    "bathtub": _t(["fixture", "sink"], roles={"basin": (("tray",), 1, True), "base": (B, 1, True)}, zones=["basin:basin"]),
    "toilet": _t(["fixture"], roles={"bowl": (("cup", "cyl", "tray"), 1, True), "tank": (B, 1, True), "seat": (("box", "cyl"), 1, True),
                 "base": (BC, 1, True)}, zones=["basin:bowl"]),
    "shower_enclosure": _t(["other_structure", "fixture"], roles={"post": (BC, 4, True), "frame": (B, 6, True), "pane": (B, 6, True),
                           "tray": (("tray", "box"), 1, True)}, note="registered 4 posts + 6 frames; panes are glass"),
    "lamp": _t(["lamp"], roles={"base": (BC, 1, True), "stem": (BC, 2, True), "shade": (("cone", "cyl", "cup", "ell"), 2, True)}),
    "display": _t(["display", "appliance"], roles={"panel": (B, 1, True), "stand": (BC, 2, True), "base": (BC, 1, True)}),
    "small_object": _t(["bottle", "cup", "bowl", "container", "book", "bag", "textile", "cushion", "decor", "fixture",
                        "appliance", "lamp", "display", "other_object"], roles={"body": (ALLS, 3, True)},
                       note="1-3 primitives (cyl / cup / tray / box)"),
    "container_open": _t(["container", "bowl", "cup", "bag", "other_object"], roles={"basin": (("tray", "cup"), 1, True),
                         "lid": (BC, 1, True)}, zones=["basin:basin"]),
    "obb": _t([c for c in CLASSES if c != "sky"], roles={"body": (("box", "cyl", "ell"), 1, True)}, gen="obb", motion=("S", "R"),
              note="one envelope: the universal degrade; clutter / unknown_object may only use this"),
}
for _k, _v in TEMPLATES.items():
    assert len(_v["roles"]) <= 8, _k
OBB_ONLY = ("clutter", "unknown_object")
GLASS_TEMPLATES = ("glass_panel", "shower_enclosure")
THIN_ROLES = ("leg", "post", "rail", "baluster", "stretcher", "back_slat", "pole", "arm", "frame", "stem", "faucet",
              "bracket", "brace", "column", "wheel", "fork", "handlebar", "crank", "glass", "pane", "leaf", "trunk")


def template_table():
    return json.loads(json.dumps(TEMPLATES))


# ------------------------------------------------------------------ geometry helpers
def Rz(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_to_R(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_of(d):
    """Rotation of a pose / part dict: R (3x3, columns = local axes in world) | quat_xyzw | yaw_deg | identity."""
    if d.get("R") is not None:
        return np.array(d["R"], float)
    if d.get("quat_xyzw") is not None:
        return quat_to_R(d["quat_xyzw"])
    return Rz(float(d.get("yaw_deg", 0.0)))


def size_of(d):
    s = d.get("size_xyz", d.get("size"))
    return None if s is None else np.array(s, float)


def corners(center, size, R):
    h = np.array(size, float) / 2
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    return c @ np.array(R, float).T + np.array(center, float)


class Prim(dict):
    """A world primitive. keys: shape, ent (entity index), role, solid, render, + geometry keys."""


def _mk(shape, center, size, R, **kw):
    return Prim(shape=shape, center=np.asarray(center, float), size=np.asarray(size, float), R=np.asarray(R, float), **kw)


def prim_corners(p):
    if p["shape"] in ("prism",):
        return p["_V"]
    if p["shape"] in ("mesh", "tube"):
        return p["V"]
    return corners(p["center"], p["size"], p["R"])


def prim_aabb(p):
    c = prim_corners(p)
    return c.min(0), c.max(0)


# ------------------------------------------------------------------ polygon helpers (prism / surface geometry)
def _area2(xy):
    return float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))


def _seg_cross(a, b, c, d):
    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2, d3, d4 = o(c, d, a), o(c, d, b), o(a, b, c), o(a, b, d)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def bridge_holes(outer, holes):
    """Outer ring (ccw) + hole rings (cw) -> one weakly simple ring (hole bridging, Eberly style, brute force)."""
    ring = [tuple(p) for p in outer]
    if _area2(np.array(ring)) < 0:
        ring = ring[::-1]
    hs = []
    for h in holes:
        h = [tuple(p) for p in h]
        if len(h) < 3:
            continue
        if _area2(np.array(h)) > 0:
            h = h[::-1]
        hs.append(h)
    hs.sort(key=lambda h: -max(p[0] for p in h))
    for h in hs:
        mi = int(np.argmax([p[0] for p in h])); M = h[mi]
        edges = [(ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring))]
        for hh in hs:
            edges += [(hh[i], hh[(i + 1) % len(hh)]) for i in range(len(hh))]
        best = None
        for j, V in enumerate(ring):
            d = (V[0] - M[0]) ** 2 + (V[1] - M[1]) ** 2
            if best is not None and d >= best[0]:
                continue
            if any(_seg_cross(M, V, a, b) for a, b in edges if a not in (M, V) and b not in (M, V)):
                continue
            best = (d, j)
        j = best[1] if best else int(np.argmin([(V[0] - M[0]) ** 2 + (V[1] - M[1]) ** 2 for V in ring]))
        hseq = h[mi:] + h[:mi + 1]
        ring = ring[:j + 1] + hseq + [ring[j]] + ring[j + 1:]
    return np.array(ring, float)


def earclip(xy):
    """Triangulate a (weakly) simple polygon given ccw or cw; returns index triples."""
    n = len(xy)
    if n < 3:
        return []
    idx = list(range(n)) if _area2(xy) > 0 else list(range(n))[::-1]
    tris = []; guard = 0

    def cr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    while len(idx) > 3 and guard < 4 * n * n + 10:
        guard += 1; m = len(idx); ok = False
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = xy[i0], xy[i1], xy[i2]
            if cr(a, b, c) <= 1e-12:
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = xy[j]
                if (abs(p[0] - a[0]) + abs(p[1] - a[1]) < 1e-12) or (abs(p[0] - b[0]) + abs(p[1] - b[1]) < 1e-12) or \
                   (abs(p[0] - c[0]) + abs(p[1] - c[1]) < 1e-12):
                    continue
                if cr(a, b, p) >= 0 and cr(b, c, p) >= 0 and cr(c, a, p) >= 0:
                    inside = True; break
            if inside:
                continue
            tris.append((i0, i1, i2)); idx.pop(k); ok = True; break
        if not ok:
            tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def point_in_poly(pts, poly):
    """pts (N,2), poly (M,2) -> bool (even-odd)."""
    x, y = pts[:, 0], pts[:, 1]; ins = np.zeros(len(pts), bool)
    px, py = poly[:, 0], poly[:, 1]; j = len(poly) - 1
    for i in range(len(poly)):
        c = ((py[i] > y) != (py[j] > y)) & (x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i] + 1e-300) + px[i])
        ins ^= c; j = i
    return ins


def prism_from_plane(frame, outer_uv, holes_uv, w0, w1, **kw):
    """Planar polygon (frame origin,u,v,w; uv rings) extruded over w in [w0, w1] -> Prim(shape=prism)."""
    o = np.array(frame["origin"], float); u = np.array(frame["u"], float); v = np.array(frame["v"], float)
    w = np.array(frame["w"], float)
    out = np.array(outer_uv, float); hol = [np.array(h, float) for h in (holes_uv or []) if len(h) >= 3]
    to3 = lambda uv, ww: o + uv[:, :1] * u + uv[:, 1:2] * v + ww * w
    V = np.concatenate([to3(out, w0), to3(out, w1)] + [to3(h, w0) for h in hol] + [to3(h, w1) for h in hol])
    return Prim(shape="prism", o=o, u=u, v=v, w=w, outer=out, holes=hol, w0=float(min(w0, w1)), w1=float(max(w0, w1)), _V=V, **kw)


def prism_mesh(p):
    o, u, v, w = p["o"], p["u"], p["v"], p["w"]
    ring = bridge_holes(p["outer"], p["holes"]) if p["holes"] else p["outer"]
    tris = earclip(ring); n = len(ring)
    to3 = lambda uv, ww: o + uv[:, :1] * u + uv[:, 1:2] * v + ww * w
    V = np.concatenate([to3(ring, p["w1"]), to3(ring, p["w0"])])
    F = [t for t in tris] + [(a + n, c + n, b + n) for a, b, c in tris]
    if p["w1"] - p["w0"] > 1e-6:
        for r in [p["outer"]] + list(p["holes"]):
            m = len(r); base = len(V); V = np.concatenate([V, to3(r, p["w1"]), to3(r, p["w0"])])
            for i in range(m):
                j = (i + 1) % m
                F += [(base + i, base + j, base + m + j), (base + i, base + m + j, base + m + i)]
    return V, np.array(F, np.int64)


# ------------------------------------------------------------------ procedural template defaults (envelope -> local parts)
def _canon(size):
    """Local axes of an envelope: x = length (forward), y = width, z = up (the format requires size_xyz in that order)."""
    return [float(s) for s in size]


def gen_parts(gen, cls, size):
    """-> {role: [local part dicts {shape, center, size, R?, axis?}]} in the envelope frame (centre at 0)."""
    L, W, H = _canon(size); z0 = -H / 2; I = np.eye(3)
    P = lambda sh, c, s, **k: dict(shape=sh, center=list(map(float, c)), size=list(map(float, s)), **k)
    if gen == "obb" or gen is None:
        return {"body": [P("box", (0, 0, 0), (L, W, H))]}
    if gen == "car":
        r = min(0.36, 0.22 * H)
        return {"body": [P("box", (0, 0, z0 + r * 0.9 + 0.25 * H), (L, W, 0.5 * H))],
                "cabin": [P("box", (-0.06 * L, 0, z0 + r * 0.9 + 0.5 * H + 0.2 * H - 0.0), (0.52 * L, 0.88 * W, max(0.4 * H - r * 0.9, 0.1)))],
                "wheel": [P("cyl", (x * L, y * 0.42 * W, z0 + r), (2 * r, 0.22, 2 * r), axis=1) for x in (-0.32, 0.32) for y in (-1, 1)]}
    if gen in ("truck", "bus"):
        r = min(0.5, 0.15 * H)
        if gen == "bus":
            return {"body": [P("box", (0, 0, z0 + r + (H - r) / 2), (L, W, H - r))],
                    "wheel": [P("cyl", (x * L, y * 0.42 * W, z0 + r), (2 * r, 0.3, 2 * r), axis=1) for x in (-0.3, 0.32) for y in (-1, 1)]}
        cab = min(2.4, 0.25 * L)
        return {"cab": [P("box", (L / 2 - cab / 2, 0, z0 + r + 0.4 * (H - r)), (cab, W, 0.8 * (H - r)))],
                "cargo": [P("box", (-cab / 2, 0, z0 + r + (H - r) / 2), (max(L - cab - 0.15, 0.2), W, H - r))],
                "wheel": [P("cyl", (x * L, y * 0.42 * W, z0 + r), (2 * r, 0.3, 2 * r), axis=1) for x in (-0.38, -0.2, 0.36) for y in (-1, 1)]}
    if gen == "two_wheeler":
        r = min(0.35, 0.3 * H)
        return {"wheel": [P("cyl", (x * L, 0, z0 + r), (2 * r, 0.06, 2 * r), axis=1) for x in (-0.33, 0.33)],
                "frame": [P("box", (0, 0, z0 + r * 1.3), (0.66 * L, 0.08, 0.12))],
                "handlebar": [P("box", (0.3 * L, 0, z0 + min(H, 1.1) * 0.9), (0.06, min(W, 0.6), 0.05))],
                "seat": [P("box", (-0.15 * L, 0, z0 + min(H, 1.0) * 0.85), (0.25, 0.14, 0.06))]}
    if gen == "mannequin":
        s = H / 1.8; w = min(W, 0.5); legw = 0.15 * s
        return {"torso": [P("box", (0, 0, z0 + 1.15 * s), (0.24 * s, 0.42 * s, 0.62 * s))],
                "head": [P("ell", (0, 0, z0 + 1.62 * s), (0.26 * s, 0.26 * s, 0.26 * s))],
                "leg": [P("box", (0, y * 0.11 * s, z0 + 0.42 * s), (0.17 * s, legw, 0.84 * s)) for y in (-1, 1)],
                "arm": [P("box", (0, y * 0.27 * s, z0 + 1.12 * s), (0.12 * s, 0.1 * s, 0.6 * s)) for y in (-1, 1)]}
    if gen == "tree":
        tr = max(0.08, min(0.35, 0.04 * max(L, W) + 0.06)); hb = 0.35 * H if H > 4 else 0.25 * H
        return {"trunk": [P("cyl", (0, 0, z0 + hb / 2 + 0.0), (2 * tr, 2 * tr, hb + 0.3 * (H - hb)), axis=2)],
                "crown": [P("ell", (0, 0, z0 + hb + (H - hb) / 2), (L, W, H - hb))]}
    if gen == "pole":
        r = max(0.04, min(0.2, 0.5 * min(L, W)))
        return {"pole": [P("cyl", (0, 0, 0), (2 * r, 2 * r, H), axis=2)]}
    if gen == "pole_assembly":
        r = 0.06 if cls != "street_light" else 0.09
        if cls == "traffic_sign":
            bh = min(0.9, 0.35 * H)
            return {"pole": [P("cyl", (0, 0, -bh / 2), (2 * r, 2 * r, H - bh), axis=2)],
                    "sign_board": [P("box", (0, 0, H / 2 - bh / 2), (max(L, 0.05), max(W, 0.05), bh))]}
        if cls == "traffic_light":
            hh = min(1.0, 0.3 * H)
            return {"pole": [P("cyl", (0, 0, -hh / 2), (2 * r, 2 * r, H - hh), axis=2)],
                    "signal_head": [P("box", (0, 0, H / 2 - hh / 2), (max(min(L, 0.45), 0.2), max(min(W, 0.45), 0.2), hh))]}
        return {"pole": [P("cyl", (0, 0, 0), (2 * r, 2 * r, H), axis=2)],
                "lamp_head": [P("box", (0, 0, H / 2 - 0.15), (max(L, 0.3), max(W, 0.3), 0.3))]}
    if gen == "cone":
        return {"body": [P("cone", (0, 0, 0.02), (L, W, H - 0.04))], "base": [P("box", (0, 0, z0 + 0.02), (L, W, 0.04))]}
    return {"body": [P("box", (0, 0, 0), (L, W, H))]}


# ------------------------------------------------------------------ compile
def _part_to_prim(part, M=None, t=None, **kw):
    """part dict (center, size_xyz, R/yaw_deg/quat, shape, axis, t, floor, hole) in a frame (M 3x3, t) -> list of Prim."""
    sh = part.get("shape", "box"); c = np.array(part["center"], float); s = size_of(part); R = rot_of(part)
    if M is not None:
        c = M @ c + t; R = M @ R
    extra = {k: part[k] for k in ("axis", "t", "floor") if k in part}
    if sh == "slab_cutout":                       # countertop with a rectangular hole: 4 boxes around the hole
        hc = np.array(part.get("hole", {}).get("center_local", [0, 0]), float); hs = np.array(part.get("hole", {}).get("size", [0, 0]), float)
        L, W, H = s; x0, x1 = -L / 2, L / 2; y0, y1 = -W / 2, W / 2
        hx0, hx1 = max(hc[0] - hs[0] / 2, x0), min(hc[0] + hs[0] / 2, x1); hy0, hy1 = max(hc[1] - hs[1] / 2, y0), min(hc[1] + hs[1] / 2, y1)
        out = []
        for (a0, a1, b0, b1) in ((x0, hx0, y0, y1), (hx1, x1, y0, y1), (hx0, hx1, y0, hy0), (hx0, hx1, hy1, y1)):
            if a1 - a0 > 1e-4 and b1 - b0 > 1e-4:
                lc = np.array([(a0 + a1) / 2, (b0 + b1) / 2, 0.0])
                out.append(_mk("box", c + R @ lc, (a1 - a0, b1 - b0, H), R, **kw))
        return out
    return [_mk(sh, c, s, R, **extra, **kw)]


def _track_at(e, f, cache):
    k = ("trk", id(e))
    if k not in cache:
        cache[k] = {int(b["frame"]): b for b in e.get("track", [])}
    return cache[k].get(int(f))


class Compiled:
    def __init__(self, sc):
        self.sc = sc; self.ents = sc.get("entities", [])
        self.static = []; self.dyn_idx = []; self.errors = []; self.cache = {}
        for i, e in enumerate(self.ents):
            try:
                if e.get("motion", "S") == "S":
                    self.static += compile_static(e, i)
                else:
                    self.dyn_idx.append(i)
            except Exception as ex:          # reported by validate(); renderer skips the entity
                self.errors.append(f"{e.get('id')}: cannot compile ({type(ex).__name__}: {ex})")

    def prims_at(self, f):
        out = list(self.static)
        for i in self.dyn_idx:
            try:
                out += compile_dynamic(self.ents[i], i, f, self.cache)
            except Exception as ex:
                self.errors.append(f"{self.ents[i].get('id')}: frame {f}: {ex}")
        return out


def _render_flags(e):
    rs = e.get("render_status") or {}
    return dict(render=(rs.get("status", "rendered") != "omitted") and e.get("presence", "present") != "absent",
                render_only=bool(e.get("render_only")))


def compile_static(e, i):
    fl = _render_flags(e); kw = dict(ent=i, **fl)
    out = []
    g = e.get("geom")
    if g:
        out += compile_geom(g, e, kw)
    parts = e.get("parts")
    tpl = TEMPLATES.get(e.get("template"), {})
    if parts:
        for role, plist in parts.items():
            solid = tpl.get("roles", {}).get(role, (None, None, True))[2]
            for p in plist:
                out += _part_to_prim(p, role=role, solid=solid, **kw)
    elif not g and e.get("pose") is not None:
        size = size_of(e); R = rot_of(e["pose"]); c = np.array(e["pose"]["center"], float)
        gp = gen_parts(tpl.get("gen") or "obb", e.get("class"), size)
        for role, plist in gp.items():
            solid = tpl.get("roles", {}).get(role, (None, None, role not in ("crown", "mass", "foliage")))[2]
            for p in plist:
                out += _part_to_prim(p, R, c, role=role, solid=solid, generated=True, **kw)
    return out


def compile_dynamic(e, i, f, cache):
    fl = _render_flags(e); kw = dict(ent=i, **fl)
    if e.get("motion") == "H":
        J = None
        k = ("jf", id(e))
        if k not in cache:
            cache[k] = {int(x["frame"]): x for x in (e.get("joints") or {}).get("frames", [])}
        jf = cache[k]
        if int(f) in jf:
            J = np.array(jf[int(f)]["xyz"], float)
        if J is not None and len(J):
            return skeleton_prims(J, e["joints"].get("parents", []), kw)
        b = _track_at(e, f, cache)
        if b is None:
            return []
        e2 = dict(e, motion="R", template="person_mannequin")
        return compile_dynamic(e2, i, f, cache)
    b = _track_at(e, f, cache)
    if b is None:
        return []
    c = np.array(b["center"], float); R = rot_of(b); size = size_of(b) if size_of(b) is not None else size_of(e)
    tpl = TEMPLATES.get(e.get("template"), {})
    parts = e.get("parts")
    if parts:   # local parts, scaled with the per-frame envelope if it changes
        ref = size_of(e) if size_of(e) is not None else size
        k = np.asarray(size, float) / np.maximum(np.asarray(ref, float), 1e-6)
        out = []
        for role, plist in parts.items():
            for p in plist:
                p2 = dict(p, center=list(np.array(p["center"], float) * k), size_xyz=list(np.array(size_of(p)) * k))
                out += _part_to_prim(p2, R, c, role=role, solid=True, **kw)
        return out
    gp = gen_parts(tpl.get("gen") or "obb", e.get("class"), size)
    out = []
    for role, plist in gp.items():
        for p in plist:
            out += _part_to_prim(p, R, c, role=role, solid=True, generated=True, **kw)
    return out


def skeleton_prims(J, parents, kw):
    out = []
    for j, pj in enumerate(parents):
        if pj is None or pj < 0 or j >= len(J) or pj >= len(J):
            continue
        a, b = J[pj], J[j]; d = b - a; L = float(np.linalg.norm(d))
        if L < 1e-3 or not np.all(np.isfinite(d)):
            continue
        z = d / L; x = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.95 else np.cross(z, [1.0, 0, 0])
        x /= np.linalg.norm(x); y = np.cross(z, x); R = np.stack([x, y, z], 1)
        w = 0.07
        out.append(_mk("box", (a + b) / 2, (w, w, L), R, role="bone", solid=True, **kw))
    if len(J) > 15:          # head: SMPL joint 15
        out.append(_mk("ell", J[15] + [0, 0, 0.08], (0.22, 0.22, 0.25), np.eye(3), role="head", solid=True, **kw))
    return out


def _thk(g, default):
    t = g.get("thickness")
    if t is None:
        rt = g.get("render_thickness")
        t = rt.get("value") if isinstance(rt, dict) else rt
    return float(t if t is not None else default)


def compile_geom(g, e, kw):
    t = g.get("type"); out = []
    cls = e.get("class")
    if t == "extruded_polygon":
        th = _thk(g, 0.1 if cls in ("wall", "building") else 0.05)
        sgn = -1 if g.get("extrude", "-w") == "-w" else 1
        out.append(prism_from_plane(g["frame"], g["outer_uv"], g.get("holes_uv"), 0.0, sgn * th, role="surface", solid=True, **kw))
    elif t == "slab_chain":
        for p in g["parts"]:
            out += compile_geom(dict(p, type=p.get("type", "extruded_polygon")), e, kw)
    elif t == "wall":
        a = np.array(g["a"], float); b = np.array(g["b"], float); z0 = float(g.get("z0", min(a[2], b[2])))
        H = float(g["height"]); th = _thk(g, 0.1)
        d = b[:2] - a[:2]; L = float(np.linalg.norm(d)); u = np.array([d[0] / L, d[1] / L, 0.0]); v = np.array([0, 0, 1.0])
        w = np.cross(v, u) * (1 if g.get("normal_side", "left") == "left" else -1)   # observed face normal: left / right of a->b
        frame = dict(origin=[a[0], a[1], z0], u=u, v=v, w=w)
        holes = [[[o["u0"], o["z0"] - z0], [o["u0"] + o["width"], o["z0"] - z0], [o["u0"] + o["width"], o["z0"] - z0 + o["height"]],
                  [o["u0"], o["z0"] - z0 + o["height"]]] for o in g.get("openings", [])]
        out.append(prism_from_plane(frame, [[0, 0], [L, 0], [L, H], [0, H]], holes, 0.0, -th, role="surface", solid=True, **kw))
    elif t == "swept_profile":
        P = np.array(g["path"], float); h = float(g.get("height") or (g.get("render_height") or {}).get("value") or 0.12)
        wd = float(g.get("width") or 0.15)
        for k in range(len(P) - 1):
            a, b = P[k], P[k + 1]; d = b - a; L = float(np.linalg.norm(d[:2]))
            if L < 1e-3:
                continue
            R = Rz(math.degrees(math.atan2(d[1], d[0])))
            out.append(_mk("box", (a + b) / 2 + [0, 0, h / 2], (L, wd, h), R, role="surface", solid=True, **kw))
    elif t == "extrusion":
        segs = g.get("segments") or [dict(poly=g["poly"], z_base=g.get("z_base"), height=g["height"])]
        for s in segs:
            poly = np.array(s["poly"], float); zb = float(s.get("z_base") if s.get("z_base") is not None else poly[:, 2].min() if poly.shape[1] > 2 else 0.0)
            frame = dict(origin=[0, 0, zb], u=[1, 0, 0], v=[0, 1, 0], w=[0, 0, 1])
            out.append(prism_from_plane(frame, poly[:, :2], s.get("holes"), 0.0, float(s["height"]), role="mass", solid=True, **kw))
    elif t == "surface_patch":
        V = np.array(g["vertices"], float); F = np.array(g["faces"], np.int64)
        out.append(Prim(shape="mesh", V=V, F=F, role="surface", solid=False, **kw))
    elif t == "decal":
        if "poly" in g:
            P = np.array(g["poly"], float)
            out.append(Prim(shape="mesh", V=P + [0, 0, 0.01], F=np.array(earclip(P[:, :2]), np.int64), role="decal", solid=False, decal=True, **kw))
        else:
            P = np.array(g["path"], float); wd = float(g.get("width", 0.15))
            for k in range(len(P) - 1):
                a, b = P[k], P[k + 1]; d = b - a; L = float(np.linalg.norm(d[:2]))
                if L < 1e-3:
                    continue
                n = np.array([-d[1], d[0], 0]) / L * wd / 2
                V = np.array([a - n, b - n, b + n, a + n]) + [0, 0, 0.01]
                out.append(Prim(shape="mesh", V=V, F=np.array([[0, 1, 2], [0, 2, 3]]), role="decal", solid=False, decal=True, **kw))
    elif t == "polyline_tube":
        P = np.array(g["path"], float); r = float(g.get("radius", 0.02))
        for k in range(len(P) - 1):
            a, b = P[k], P[k + 1]; d = b - a; L = float(np.linalg.norm(d))
            if L < 1e-3:
                continue
            z = d / L; x = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.95 else np.cross(z, [1.0, 0, 0]); x /= np.linalg.norm(x)
            out.append(_mk("cyl", (a + b) / 2, (2 * r, 2 * r, L), np.stack([x, np.cross(z, x), z], 1), axis=2, role="cable", solid=False, **kw))
    elif t == "legacy_mesh":      # old2v02 conversion of pre-v0.2 poly slabs (never valid v0.2; rendering only)
        out.append(Prim(shape="mesh", V=np.array(g["vertices"], float), F=np.array(g["faces"], np.int64), role="legacy", solid=False, **kw))
    elif t == "opening":
        # an opening has no solid of its own; its leaf / frame / glass are parts (roles) of the same entity
        pass
    else:
        raise ValueError(f"unknown geom type {t}")
    return out


# ------------------------------------------------------------------ inside tests / sampling (assembly checks)
def _local(p, X):
    return (X - p["center"]) @ p["R"]


def inside(p, X, pad=0.0):
    sh = p["shape"]
    if sh == "prism":
        d = X - p["o"]; uu = d @ p["u"]; vv = d @ p["v"]; ww = d @ p["w"]
        m = (ww >= p["w0"] - pad) & (ww <= p["w1"] + pad)
        if not m.any():
            return m
        uv = np.stack([uu[m], vv[m]], 1); ins = point_in_poly(uv, p["outer"])
        for h in p["holes"]:
            ins &= ~point_in_poly(uv, h)
        out = np.zeros(len(X), bool); out[np.nonzero(m)[0][ins]] = True
        return out
    if sh in ("mesh",):
        return np.zeros(len(X), bool)
    L = _local(p, X); h = p["size"] / 2 + pad
    box = np.all(np.abs(L) <= h, 1)
    if sh in ("box", "slab_cutout"):
        return box
    if sh == "cyl":
        a = int(p.get("axis", 2)); o = [k for k in range(3) if k != a]
        return (np.abs(L[:, a]) <= h[a]) & ((L[:, o[0]] / max(h[o[0]], 1e-6)) ** 2 + (L[:, o[1]] / max(h[o[1]], 1e-6)) ** 2 <= 1)
    if sh == "ell":
        return np.sum((L / np.maximum(h, 1e-6)) ** 2, 1) <= 1
    if sh == "cone":
        zt = (L[:, 2] + h[2]) / max(2 * h[2], 1e-6); r = 1 - zt
        return (zt >= 0) & (zt <= 1) & ((L[:, 0] / max(h[0], 1e-6)) ** 2 + (L[:, 1] / max(h[1], 1e-6)) ** 2 <= r ** 2)
    if sh in ("tray", "cup"):
        cav = cavity(p)
        return box & ~inside(cav, X) if cav is not None else box
    return box


def cavity(p):
    """Open cavity of a tray / cup part as a box / cyl Prim (reserved empty space), or None."""
    if p["shape"] not in ("tray", "cup"):
        return None
    L, W, H = p["size"]; t = float(p.get("t", 0.03 if p["shape"] == "cup" else 0.05)); fl = float(p.get("floor", 0.03 if p["shape"] == "cup" else 0.05))
    t = min(t, 0.45 * min(L, W)); fl = min(fl, H)
    c = p["center"] + p["R"] @ np.array([0, 0, fl / 2]); s = np.array([L - 2 * t, W - 2 * t, H - fl])
    if np.any(s <= 0):
        return None
    return _mk("cyl" if p["shape"] == "cup" else "box", c, s, p["R"], axis=2)


def sample(p, n=7):
    """Points of a solid primitive (grid in its envelope, filtered by inside)."""
    if p["shape"] == "prism":
        lo, hi = prim_aabb(p)
    elif p["shape"] in ("mesh",):
        return np.zeros((0, 3))
    else:
        g = (np.arange(n) + 0.5) / n - 0.5
        G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) * p["size"]
        X = G @ p["R"].T + p["center"]
        return X[inside(p, X, 1e-9)]
    # prism: sample in plane coordinates
    uv0, uv1 = p["outer"].min(0), p["outer"].max(0)
    k = max(4, int(min(60, 4 * max(uv1 - uv0) / 0.25)))
    uu, vv = np.meshgrid(np.linspace(uv0[0], uv1[0], k), np.linspace(uv0[1], uv1[1], k), indexing="ij")
    ww = np.linspace(p["w0"], p["w1"], 3)
    pts = []
    for w_ in ww:
        pts.append(p["o"] + uu.reshape(-1, 1) * p["u"] + vv.reshape(-1, 1) * p["v"] + w_ * p["w"])
    X = np.concatenate(pts)
    return X[inside(p, X, 1e-9)]


# ------------------------------------------------------------------ zones (§4.2 reserved empty space)
def zones_of(e, prims):
    """-> [(kind, zone Prim, allowed_intruder_note)] for one entity from its compiled prims."""
    tpl = TEMPLATES.get(e.get("template"), {}); out = []
    for z in tpl.get("zones", []):
        kind, _, role = z.partition(":")
        if kind == "under_top":
            tops = [p for p in prims if p.get("role") == role and p["shape"] != "prism"]
            if not tops:
                continue
            lo = min(prim_aabb(p)[0][2] for p in prims)
            for tp in tops:
                R = tp["R"]; zb = tp["center"][2] - tp["size"][2] / 2
                if e.get("variant") == "solid":
                    continue
                hgt = zb - 0.01 - (lo + 0.03)
                if hgt < 0.08:
                    continue
                s = np.array([max(tp["size"][0] - 0.12, 0.02), max(tp["size"][1] - 0.12, 0.02), hgt])
                c = np.array([tp["center"][0], tp["center"][1], lo + 0.03 + hgt / 2])
                out.append((kind, _mk("box", c, s, R)))
        elif kind == "basin":
            for p in prims:
                if p.get("role") == role:
                    cv = cavity(p)
                    if cv is not None:
                        out.append((kind, cv))
        elif kind == "cells":
            sh = sorted([p for p in prims if p.get("role") in ("shelf", "top", "bottom")], key=lambda p: p["center"][2])
            for a, b in zip(sh[:-1], sh[1:]):
                za = a["center"][2] + a["size"][2] / 2; zb = b["center"][2] - b["size"][2] / 2
                if zb - za < 0.08:
                    continue
                if e.get("variant") == "closed":
                    continue
                s = np.array([max(min(a["size"][0], b["size"][0]) - 0.06, 0.02), max(min(a["size"][1], b["size"][1]) - 0.06, 0.02), zb - za - 0.02])
                c = np.array([(a["center"][0] + b["center"][0]) / 2, (a["center"][1] + b["center"][1]) / 2, (za + zb) / 2])
                out.append((kind, _mk("box", c, s, a["R"])))
        elif kind == "passage":
            g = e.get("geom") or {}
            cw = (g.get("corners_world") or (e.get("opening") or {}).get("corners_world"))
            if cw and e.get("class") == "door" and e.get("variant") != "frame_only":
                Q = np.array(cw, float); u = Q[1] - Q[0]; v = Q[3] - Q[0]
                if np.linalg.norm(u) > 0.2 and np.linalg.norm(v) > 0.5:
                    uu = u / np.linalg.norm(u); vv = v - (v @ uu) * uu; vv /= np.linalg.norm(vv); ww = np.cross(uu, vv)
                    R = np.stack([uu, vv, ww], 1)
                    s = np.array([np.linalg.norm(u) - 0.1, np.linalg.norm(v) - 0.1, 0.12])
                    out.append((kind, _mk("box", Q.mean(0), s, R)))
        elif kind == "under_roof":
            roofs = [p for p in prims if p.get("role") == "roof"]
            lo = min(prim_aabb(p)[0][2] for p in prims) if prims else 0
            for rp in roofs:
                zb = rp["center"][2] - rp["size"][2] / 2; hgt = zb - lo - 0.1
                if hgt > 0.5:
                    out.append((kind, _mk("box", [rp["center"][0], rp["center"][1], lo + 0.05 + hgt / 2],
                                          [max(rp["size"][0] - 0.3, 0.1), max(rp["size"][1] - 0.3, 0.1), hgt], rp["R"])))
    return out


def zone_points(zone, step=0.02, cap=30):
    n = np.clip(np.ceil(zone["size"] / step).astype(int), 3, cap)
    axes = [(np.arange(k) + 0.5) / k - 0.5 for k in n]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3) * zone["size"]
    X = G @ zone["R"].T + zone["center"]
    return X[inside(zone, X, 1e-9)]


def penetration(zone, prims, X=None):
    """How deep solid prims reach into a zone: max distance (m) from the zone boundary of a zone grid point (2 cm grid)
    that lies inside any of the prims, and the number of occupied grid points."""
    X = zone_points(zone) if X is None else X
    occ = np.zeros(len(X), bool)
    for p in prims:
        lo, hi = prim_aabb(p)
        m = np.all((X >= lo - 1e-6) & (X <= hi + 1e-6), 1) & ~occ
        if m.any():
            occ[np.nonzero(m)[0][inside(p, X[m])]] = True
    if not occ.any():
        return 0.0, 0
    L = _local(zone, X[occ]); h = zone["size"] / 2
    if zone["shape"] == "cyl":
        r = np.sqrt((L[:, 0] / max(h[0], 1e-6)) ** 2 + (L[:, 1] / max(h[1], 1e-6)) ** 2)
        d = np.minimum((1 - r) * min(h[0], h[1]), h[2] - np.abs(L[:, 2]))
    else:
        d = np.min(h - np.abs(L), 1)
    return float(d.max()), int(occ.sum())


# ------------------------------------------------------------------ ray casting (grounding)
def ray_down(tris, x, y, z_from):
    """Highest triangle hit below z_from on the vertical line (x,y); tris (m,3,3). -> z or None."""
    if not len(tris):
        return None
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    lo = np.minimum(np.minimum(a, b), c); hi = np.maximum(np.maximum(a, b), c)
    m = (lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= y) & (hi[:, 1] >= y) & (lo[:, 2] <= z_from)
    if not m.any():
        return None
    a, b, c = a[m], b[m], c[m]
    v0 = b[:, :2] - a[:, :2]; v1 = c[:, :2] - a[:, :2]; v2 = np.array([x, y]) - a[:, :2]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]; ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1)
    s = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den; t = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    hit = ok & (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)
    if not hit.any():
        return None
    z = a[:, 2] + s * (b[:, 2] - a[:, 2]) + t * (c[:, 2] - a[:, 2])
    z = z[hit]; z = z[z <= z_from + 1e-6]
    return float(z.max()) if len(z) else None


# ------------------------------------------------------------------ validator (§1, §2, §4.1, §5.1, §5.2)
def _is_glassy(e):
    st = str(e.get("subtype", "")).lower()
    return (e.get("template") in GLASS_TEMPLATES or "glass" in st or "mirror" in st or
            (e.get("parts") or {}).get("glass") or (e.get("parts") or {}).get("pane"))


def _geom_fields(e):
    f = []
    for k in ("pose", "size_xyz", "geom", "track", "joints"):
        if e.get(k) is not None:
            f.append(k)
    for r in (e.get("parts") or {}):
        f.append(f"parts.{r}")
    return f


def validate(sc, ctx=None, tris_fn=None):
    """ctx: {dataset, outdoor, cams (N,3) camera centres, n_frames}. tris_fn(prims) -> (m,3,3) world triangles (for the
    grounding ray cast; renderer supplies it). Returns {"hard": [...], "warn": [...], "stats": {...}}."""
    ctx = ctx or {}; H, W = [], []
    hard = lambda m: H.append(m)
    warn = lambda m: W.append(m)
    for k, want in (("format", FORMAT), ("template_lib_version", TEMPLATE_LIB), ("classes_version", CLASSES_VERSION)):
        if sc.get(k) != want:
            hard(f"top-level {k} must be {want!r} (got {sc.get(k)!r})")
    sm = sc.get("scale_mode")
    if sm not in ENUMS["scale_mode"]:
        hard(f"scale_mode must be metric | relative (got {sm!r})")
    rel = sm == "relative"
    if ctx.get("dataset") in ("dl3dv", "spatialvid") and sm != "relative":
        hard(f"{ctx['dataset']} is relative-scale: scale_mode must be 'relative'")
    S2S = sc.get("source_to_scene")
    if not (isinstance(S2S, list) and len(S2S) == 4 and all(len(r) == 4 for r in S2S)):
        hard("source_to_scene must be a 4x4 matrix")
    srcs = sc.get("sources")
    if not isinstance(srcs, dict) or not srcs:
        hard("sources must be a non-empty table {id: {kind, ref, inputs}}"); srcs = {}
    for sid, s in srcs.items():
        if not isinstance(s, dict) or s.get("kind") not in SOURCE_KINDS:
            hard(f"source {sid}: kind must be one of {SOURCE_KINDS}")
        elif not isinstance(s.get("ref"), str) or not isinstance(s.get("inputs"), list):
            hard(f"source {sid}: needs ref (str) and inputs (list)")
    ents = sc.get("entities")
    if not isinstance(ents, list):
        hard("entities must be a list"); return dict(hard=H, warn=W, stats={})
    ids = [str(e.get("id")) for e in ents]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        hard(f"duplicate entity ids: {dup[:10]}")
    byid = {str(e.get("id")): e for e in ents}
    nfr = ctx.get("n_frames")
    asm = {}
    for e in ents:
        eid = str(e.get("id")); cls = e.get("class"); tn = e.get("template"); tpl = TEMPLATES.get(tn)
        P = f"entity {eid}"
        if e.get("layer") not in ENUMS["layer"]:
            hard(f"{P}: layer must be structure | object")
        if cls not in CLASSES:
            hard(f"{P}: class {cls!r} not in classes-0.2"); continue
        if cls == "sky":
            hard(f"{P}: sky generates no geometry (use backdrop)"); continue
        if tpl is None:
            hard(f"{P}: template {tn!r} is not registered in {TEMPLATE_LIB}"); continue
        if cls not in tpl["classes"]:
            hard(f"{P}: template {tn} does not admit class {cls}")
        if cls in OBB_ONLY and tn != "obb":
            hard(f"{P}: {cls} may only use template obb (no parts)")
        if tpl["variants"] and e.get("variant") not in tpl["variants"]:
            hard(f"{P}: variant must be one of {tpl['variants']} (got {e.get('variant')!r})")
        mo = e.get("motion", "S")
        if mo not in ENUMS["motion"] or mo not in tpl["motion"]:
            hard(f"{P}: motion {mo!r} not allowed for template {tn} ({tpl['motion']})")
        # geometry presence
        if tpl["geom"]:
            g = e.get("geom")
            if not isinstance(g, dict) or g.get("type") not in tpl["geom"]:
                hard(f"{P}: template {tn} needs geom.type in {tpl['geom']}")
            elif g["type"] == "surface_patch" and len(g.get("vertices", [])) > 4000:
                hard(f"{P}: surface_patch vertex budget 4000 exceeded ({len(g['vertices'])})")
        if mo == "S" and not tpl["geom"] and e.get("pose") is None:
            hard(f"{P}: static object needs pose + size_xyz (envelope)")
        if mo == "S" and e.get("track"):
            hard(f"{P}: static entities store one pose, not a track")
        if mo in ("R", "H"):
            tr = e.get("track") or []
            if not tr and mo == "R":
                hard(f"{P}: motion R needs track [{{frame, t, center, R|yaw_deg, size_xyz}}]")
            fr = [b.get("frame") for b in tr]
            if any(not isinstance(x, int) for x in fr) or len(set(fr)) != len(fr):
                hard(f"{P}: track frames must be unique integers")
            if any("t" not in b for b in tr):
                hard(f"{P}: every track entry needs t (seconds, labelpack time)")
            if nfr and any(isinstance(x, int) and not 0 <= x < nfr for x in fr):
                hard(f"{P}: track frame outside 0..{nfr - 1}")
            if cls in VEHICLES:
                bad = [b["frame"] for b in tr if size_of(b) is not None and size_of(b)[0] + 1e-6 < size_of(b)[1]]
                if bad:
                    hard(f"{P}: vehicle size_xyz must have x (length) >= y (width) (frames {bad[:5]})")
        if size_of(e) is not None and (len(size_of(e)) != 3 or np.any(size_of(e) <= 0)):
            hard(f"{P}: size_xyz must be 3 positive numbers")
        if cls in VEHICLES and mo == "S" and size_of(e) is not None and size_of(e)[0] + 1e-6 < size_of(e)[1]:
            hard(f"{P}: vehicle size_xyz must have x (length) >= y (width)")
        # parts / roles (§4.1)
        parts = e.get("parts") or {}
        if not isinstance(parts, dict):
            hard(f"{P}: parts must be {{role: [primitives]}} (anonymous part lists are not allowed)"); parts = {}
        for role, plist in parts.items():
            if role not in tpl["roles"]:
                hard(f"{P}: role {role!r} is not a named part of template {tn} ({list(tpl['roles'])})"); continue
            shapes, mx, _ = tpl["roles"][role]
            if not isinstance(plist, list) or not plist:
                hard(f"{P}: parts.{role} must be a non-empty list"); continue
            if mx is not None and len(plist) > mx:
                hard(f"{P}: parts.{role} has {len(plist)} > {mx} allowed")
            for p in plist:
                if p.get("shape", "box") not in shapes:
                    hard(f"{P}: parts.{role} shape {p.get('shape', 'box')!r} not allowed ({shapes})")
                if any(k not in p for k in ("center",)) or size_of(p) is None:
                    hard(f"{P}: parts.{role} entries need center + size_xyz")
                elif np.any(size_of(p) <= 0):
                    hard(f"{P}: parts.{role} non-positive size")
                elif max(size_of(p)) < 0.01 and role not in THIN_ROLES:
                    warn(f"{P}: parts.{role} smaller than 1 cm: fragment?")
        npart = sum(len(v) for v in parts.values() if isinstance(v, list))
        if npart > 12:
            warn(f"{P}: {npart} parts (> 12: manual review, not rejected)")
        if tpl["roles"] and not tpl["geom"] and not parts and not tpl.get("gen"):
            hard(f"{P}: template {tn} has no default generator: give parts")
        # evidence (§2)
        pv = e.get("provenance")
        if not isinstance(pv, dict) or not pv:
            hard(f"{P}: provenance {{param path: source id}} is required")
        else:
            if set(pv) & {"*", "all", "entity", "object", "whole"}:
                hard(f"{P}: provenance must be per parameter, not one source for the whole entity")
            for k, v in pv.items():
                if v not in srcs:
                    hard(f"{P}: provenance[{k}] -> unknown source {v!r}")
            for gf in _geom_fields(e):
                if not any(k == gf or k.startswith(gf + ".") or gf.startswith(k + ".") for k in pv):
                    hard(f"{P}: no provenance for {gf}")
            if len(_geom_fields(e)) >= 2 and len(pv) < 2:
                hard(f"{P}: a single provenance entry for several parameters")
        for k in ("presence", "visibility"):
            if e.get(k) is not None and e[k] not in ENUMS[k]:
                hard(f"{P}: {k} must be one of {ENUMS[k]}")
        for k, v in (e.get("missing") or {}).items():
            if v not in ENUMS["missing"]:
                hard(f"{P}: missing.{k} must be one of {ENUMS['missing']}")
        if e.get("extent") is not None and (e["extent"] or {}).get("scope") not in ENUMS["scope"]:
            hard(f"{P}: extent.scope must be one of {ENUMS['scope']}")
        rs = e.get("render_status")
        if rs is not None:
            if rs.get("status") not in ENUMS["render_status"]:
                hard(f"{P}: render_status.status must be rendered | omitted")
            elif rs["status"] == "omitted" and not rs.get("reason"):
                hard(f"{P}: render_status omitted needs a reason")
        if _is_glassy(e):
            for k in ("see_through", "blocks_motion"):
                if e.get(k) not in (True, False, "unknown"):
                    hard(f"{P}: glass / mirror / see-through entity needs {k} (true | false | 'unknown')")
        if cls in ("tree", "vegetation", "shrub") and e.get("blocks_motion") is True:
            warn(f"{P}: vegetation crown blocks_motion=true (default is unknown)")
        if cls == "person" and tn == "person_mannequin":
            if e.get("body_pose") != "unknown" or e.get("synthetic_glyph") is not True:
                hard(f"{P}: box-only person needs body_pose='unknown' and synthetic_glyph=true")
        if mo == "H":
            J = e.get("joints") or {}
            if not J.get("parents") or not isinstance(J.get("frames"), list):
                hard(f"{P}: motion H needs joints {{names, parents, frames:[{{frame, t, xyz}}]}}")
        for k, cls_ok in (("mounted_on", None), ("rider_of", ("bicycle", "motorcycle")), ("support_surface", None),
                          ("host_wall", ("wall", "building"))):
            ref = e.get(k)
            if ref is None:
                continue
            if str(ref) not in byid:
                hard(f"{P}: {k} -> unknown entity {ref!r}")
            elif cls_ok and byid[str(ref)].get("class") not in cls_ok:
                hard(f"{P}: {k} must reference a {cls_ok} entity")
        if e.get("assembly_id") is not None:
            asm.setdefault(str(e["assembly_id"]), []).append(eid)
        if e.get("relations") or e.get("contact") or e.get("inside") or e.get("supported_by"):
            warn(f"{P}: general relations are not stored in v0.2 (§2.6); dropped by consumers")
        # import assertion: ground surfaces face +z
        g = e.get("geom") or {}
        if cls in GROUND_SURF and g.get("type") in ("extruded_polygon", "slab_chain"):
            for q in (g.get("parts") or [g]):
                fr = q.get("frame") or {}
                if fr and np.array(fr.get("w", [0, 0, 1]), float)[2] < 0.5:
                    hard(f"{P}: ground surface normal (frame.w) must point up (+z)"); break
    for a, m in asm.items():
        if len(m) < 2:
            warn(f"assembly_id {a}: only one member ({m[0]})")
    # compile + geometry checks
    comp = Compiled(sc)
    for msg in comp.errors:
        hard(msg)
    st = comp.static
    per = {}
    for p in st:
        per.setdefault(p["ent"], []).append(p)
    # grid tiles as entities (§4 roads / §5.1): many same-class surface entities with equal axis-aligned footprints on a lattice
    for cls in ("road", "sidewalk", "ground", "terrain", "floor", "ceiling", "wall", "crosswalk", "parking"):
        boxes = []
        for i, ps in per.items():
            if ents[i].get("class") != cls:
                continue
            lo = np.min([prim_aabb(p)[0] for p in ps], 0); hi = np.max([prim_aabb(p)[1] for p in ps], 0)
            boxes.append((lo, hi))
        if len(boxes) >= 8:
            sz = np.array([np.round(b[1][:2] - b[0][:2], 1) for b in boxes]); cen = np.array([(b[0][:2] + b[1][:2]) / 2 for b in boxes])
            vals, cnt = np.unique(sz, axis=0, return_counts=True)
            k = int(np.argmax(cnt)); s0 = vals[k]
            if cnt[k] >= 8 and np.all(s0 > 0.5):
                sel = np.all(np.abs(sz - s0) < 0.05, 1); r = (cen[sel] / s0) % 1.0
                spread = np.minimum(r.std(0), (((r + 0.5) % 1.0)).std(0))
                if np.all(spread < 0.08):
                    hard(f"{cls}: {int(cnt[k])} entities are equal {s0[0]:.1f} x {s0[1]:.1f} m tiles on a lattice - computation grid used as entities; merge connected regions")
    # alarm lines (§5.2)
    nobj = sum(1 for e in ents)
    lim = 500 if ctx.get("outdoor") else 250
    if nobj > lim:
        warn(f"{nobj} entities > {lim} ({'outdoor' if ctx.get('outdoor') else 'indoor'} alarm line; review, nothing removed)")
    # assembly check 1: structural filling of reserved-empty space
    zone_list = []
    for i, e in enumerate(ents):
        if e.get("motion", "S") != "S":
            continue
        for kind, z in zones_of(e, per.get(i, [])):
            zone_list.append((i, kind, z))
    tol = 0.02
    zlo_hi = [(i, kind, z, prim_aabb(z)) for i, kind, z in zone_list]
    for i, kind, z, (zlo, zhi) in zlo_hi:
        for j, ps in per.items():
            if j == i or ents[j].get("class") not in STRUCTURAL_FILL:
                continue
            if ents[j].get("render_only"):
                continue
            lo = np.min([prim_aabb(p)[0] for p in ps], 0); hi = np.max([prim_aabb(p)[1] for p in ps], 0)
            if np.any(hi < zlo) or np.any(lo > zhi):
                continue
            d, n = penetration(z, [p for p in ps if p.get("solid", True) and p.get("render", True) and p["shape"] != "mesh"])
            if d > tol and not rel:
                hard(f"structural filling: {ents[j].get('id')} ({ents[j].get('class')}) enters the {kind} reserved space of "
                     f"{ents[i].get('id')} by {100 * d:.1f} cm")
            elif d > tol and rel:
                warn(f"(relative scale) {ents[j].get('id')} enters the {kind} space of {ents[i].get('id')}")
    # assembly check 2: passage - camera path not inside walls / solid entities
    cams = ctx.get("cams")
    if cams is not None and len(cams):
        C_ = np.asarray(cams, float)
        for i, ps in per.items():
            e = ents[i]
            if e.get("render_only") or e.get("blocks_motion") in (False, "unknown") or e.get("class") in ("tree", "vegetation", "shrub", "hedge", "overhead_cable"):
                continue
            for p in ps:
                if not p.get("solid", True) or p["shape"] in ("mesh",):
                    continue
                lo, hi = prim_aabb(p)
                m = np.all((C_ >= lo) & (C_ <= hi), 1)
                if m.any() and inside(p, C_[m]).any():
                    k = int(np.nonzero(m)[0][np.nonzero(inside(p, C_[m]))[0][0]])
                    hard(f"passage: camera of frame {ctx.get('cam_frames', list(range(len(C_))))[k]} is inside {e.get('id')} ({e.get('class')}/{p.get('role')})")
                    break
    # assembly check 3: grounding (support surface under standing objects)
    if tris_fn is not None:
        tol_g = (0.15 if ctx.get("outdoor") else 0.05)
        SUP = GROUND_SURF + ("table", "counter", "cabinet", "stairs", "shelf", "bed", "sofa", "building", "other_structure", "curb", "rock")
        tl, te = [], []
        for j, qs in per.items():
            if ents[j].get("class") in SUP and ents[j].get("motion", "S") == "S":
                t_ = tris_fn(qs); tl.append(t_); te.append(np.full(len(t_), j))
        tri_all = np.concatenate(tl) if tl else np.zeros((0, 3, 3)); tri_ent = np.concatenate(te) if te else np.zeros(0, int)
        tri_cache = {}
        for i, ps in per.items():
            e = ents[i]
            if e.get("class") not in GROUNDED or e.get("mounted_on") or e.get("layer") == "structure" or e.get("render_only"):
                continue
            if e.get("presence") == "absent":
                continue
            lo = np.min([prim_aabb(p)[0] for p in ps], 0); hi = np.max([prim_aabb(p)[1] for p in ps], 0)
            cx, cy = (lo[:2] + hi[:2]) / 2
            if e.get("support_surface") is not None and str(e["support_surface"]) in byid:
                j = ids.index(str(e["support_surface"])); cand = per.get(j, [])
                tri = tris_fn(cand) if cand else np.zeros((0, 3, 3))
            else:
                tri = tri_cache.get(i)
                if tri is None:
                    tri = tri_all[tri_ent != i] if len(tri_all) else tri_all
            # probe at the footprint centre and the 4 quarter points; take the highest support
            zs = []
            for fx, fy in ((0, 0), (-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)):
                x = cx + fx * (hi[0] - lo[0]); y = cy + fy * (hi[1] - lo[1])
                z = ray_down(tri, x, y, lo[2] + (0.3 if not rel else 0.1 * (hi[2] - lo[2])))
                if z is not None:
                    zs.append(z)
            Hh = max(hi[2] - lo[2], 1e-3)
            if not zs:
                (warn if rel else hard)(f"grounding: no support surface under {e.get('id')} ({e.get('class')})")
                continue
            gap = lo[2] - max(zs)
            if rel:
                if abs(gap) > 0.1 * Hh:
                    warn(f"(relative scale) grounding: {e.get('id')} gap {gap:.3g} units ({100 * gap / Hh:.0f}% of its height)")
            elif gap > tol_g:
                hard(f"grounding: {e.get('id')} ({e.get('class')}) floats {100 * gap:.0f} cm above its support")
            elif gap < -max(tol_g, 0.1):
                hard(f"grounding: {e.get('id')} ({e.get('class')}) sinks {-100 * gap:.0f} cm into its support")
    stats = dict(entities=len(ents), structure=sum(1 for e in ents if e.get("layer") == "structure"),
                 objects=sum(1 for e in ents if e.get("layer") == "object"),
                 dynamic=sum(1 for e in ents if e.get("motion", "S") != "S"),
                 parts=sum(sum(len(v) for v in (e.get("parts") or {}).values() if isinstance(v, list)) for e in ents),
                 templates=dict(sorted({t: sum(1 for e in ents if e.get("template") == t) for t in {e.get("template") for e in ents}}.items(),
                                       key=lambda kv: -kv[1])[:20]),
                 static_prims=len(st), zones=len(zone_list), hard=len(H), warn=len(W))
    return dict(hard=H, warn=W, stats=stats)
