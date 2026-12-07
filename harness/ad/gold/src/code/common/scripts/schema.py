"""gt_blockout scene.json schema additions (v3.5: shaped indoor parts, aerial land-cover surfaces) + a light validator.

Objects (unchanged): {id, category, kind in static|dynamic|human|stuff, boxes: [{frame, center, size, R}], parts?, poly?}
  parts: static objects (indoor; outdoor too -- gpu_render.outdoor_parts draws them); each part is a world box {center, size, R, m?} = its ENVELOPE, plus
    shape  "box" (default) | "cyl" | "tray" | "cup" | "ell" | "cone"     -- geometry in prim_shapes.py
           ell  = solid ellipsoid inscribed in the box; cone = solid cone, base on local -z, apex at +z (tree crowns --
                  ell for every crown, cone only for a conifer the photos show as conical)
    axis   cyl only: local axis of the cylinder (0/1/2, default 2)
    t      tray / cup: wall thickness (m)
    floor  tray / cup: floor thickness (m); the open side is local +z
    fit    optional provenance of the shape fit (circularity / hollowness evidence), ignored by renderers
  poly objects: {id, category, kind:"stuff", poly: [[x,y,z],...] (closed outline, world), height?, thickness?}
    aerial land cover (conv_dronescapes / drone_roads): category road | sidewalk | path | water,
    a thin slab lying just above the terrain (thickness ~0.05-0.1 m)
Renderers: gpu_render.py (torch) and render_scene.py (Blender) both implement every shape / category here.
"""
PART_SHAPES = ("box", "cyl", "tray", "cup", "ell", "cone")      # + ell, cone (renderers already draw them)
POLY_CATEGORIES = ("road", "drivable_area", "lane", "sidewalk", "walkway", "path", "carpark", "parking", "crosswalk",
                   "ped_crossing", "marking", "curb", "ground", "terrain", "grass", "water", "building", "window")


def validate(sc):
    """-> list of problems (empty = ok)."""
    bad = []
    for o in sc.get("objects", []):
        oid = o.get("id")
        if "poly" in o:
            if len(o["poly"]) < 3:
                bad.append(f"{oid}: poly with <3 vertices")
            continue
        if not o.get("boxes"):
            bad.append(f"{oid}: no boxes")
        for p in o.get("parts") or []:
            sh = p.get("shape", "box")
            if sh not in PART_SHAPES:
                bad.append(f"{oid}: unknown part shape {sh}")
            if any(k not in p for k in ("center", "size", "R")):
                bad.append(f"{oid}: part without center/size/R")
            if sh == "cyl" and int(p.get("axis", 2)) not in (0, 1, 2):
                bad.append(f"{oid}: cyl axis")
            if sh in ("tray", "cup") and not (0 < float(p.get("floor", 0.05)) <= p["size"][2] and 0 < float(p.get("t", 0.05))):
                bad.append(f"{oid}: {sh} floor/t out of range")
    return bad


if __name__ == "__main__":
    import json, sys
    for f in sys.argv[1:]:
        b = validate(json.load(open(f))); print(f, "OK" if not b else b[:10])
