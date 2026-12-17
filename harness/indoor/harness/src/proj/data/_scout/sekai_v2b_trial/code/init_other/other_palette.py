"""init_other_v21 display palette = indoor_v20 in_palette + outdoor families, applied to indoor AND outdoor scenes (copy of
indoor/in_palette.py; original docstring follows)
indoor_v20 display palette for indoor scenes (gpu_render paints every indoor part a per-category GREY, gray_for = 0.68 + 0.27 h01(cat);
category COLOURS requested). Display only: geometry / depth / ids are untouched; outdoor scenes are untouched (hd_patch
palette). One colour per category family (keyword match on the category name, first hit wins), brightness +-6 % by object id so
neighbouring instances of one class stay distinguishable; table / chair legs (part material "leg") 15 % darker. Polygon slabs of
floor / ceiling / wall get the same colours (SURF_RGB).
  import gpu_render as GR; import in_palette; in_palette.install(GR)   (after people_patch / hd_patch)"""
PAL = [
    (("terrain", "grass", "lawn", "field", "dirt", "sand", "mud", "gravel"), (0.52, 0.62, 0.36)), (("water", "river", "sea", "lake", "pool"), (0.30, 0.52, 0.80)),
    (("road", "crosswalk", "parking", "rail"), (0.40, 0.40, 0.43)), (("sidewalk", "curb", "path", "pavement"), (0.74, 0.72, 0.68)),
    (("building", "house", "facade", "skyscraper", "roof", "bridge"), (0.86, 0.72, 0.56)), (("car", "truck", "bus", "vehicle", "van", "bicycle", "motorcycle"), (0.78, 0.30, 0.28)),
    (("fence", "bollard", "pole", "street_lamp", "street lamp", "traffic"), (0.55, 0.50, 0.62)), (("umbrella", "tent", "shelter", "awning"), (0.85, 0.45, 0.55)),
    (("ceiling",), (0.93, 0.93, 0.95)), (("floor", "ground"), (0.62, 0.48, 0.34)), (("wall", "baseboard", "skirting"), (0.86, 0.83, 0.76)),
    (("door",), (0.55, 0.36, 0.22)), (("window", "glass", "mirror"), (0.58, 0.76, 0.88)),
    (("column", "pillar", "beam", "partition", "structure", "stair", "railing", "niche", "fireplace"), (0.78, 0.76, 0.72)),
    (("sink", "bathtub", "bath", "toilet", "shower", "basin"), (0.86, 0.89, 0.92)),
    (("refrigerator", "fridge", "oven", "microwave", "washer", "dishwasher", "appliance", "display", "monitor", "tv", "television",
      "computer", "laptop", "screen", "electronic", "printer", "speaker", "keyboard"), (0.26, 0.28, 0.31)),
    (("lamp", "light", "chandelier"), (0.95, 0.84, 0.45)), (("plant", "vegetation", "flower", "tree", "shrub", "bush", "hedge"), (0.35, 0.62, 0.30)),
    (("sofa", "couch", "armchair"), (0.45, 0.56, 0.42)), (("bed", "mattress"), (0.82, 0.74, 0.62)),
    (("chair", "seat", "stool", "bench"), (0.32, 0.46, 0.66)), (("table", "desk"), (0.66, 0.47, 0.30)),
    (("cabinet", "counter", "shelf", "shelves", "wardrobe", "dresser", "drawer", "cupboard", "bookcase", "nightstand", "closet", "rack"), (0.74, 0.58, 0.40)),
    (("cushion", "pillow", "textile", "curtain", "blind", "blanket", "towel", "rug", "carpet", "mat", "cloth", "clothes"), (0.80, 0.56, 0.50)),
    (("book",), (0.70, 0.32, 0.26)), (("bottle", "cup", "glassware", "vase", "jar", "mug"), (0.45, 0.66, 0.72)),
    (("bag", "box", "container", "bin", "basket", "suitcase", "crate", "package"), (0.64, 0.62, 0.44)),
    (("decor", "picture", "frame", "poster", "painting", "clock", "whiteboard", "board", "sign"), (0.82, 0.66, 0.36)),
    (("fixture", "pipe", "radiator", "vent", "cable", "switch", "socket", "heater", "fan"), (0.60, 0.60, 0.63)),
    (("person", "human", "pedestrian"), (0.80, 0.58, 0.42)),
]
OTHER = (0.72, 0.72, 0.72)
SAT = 1.8


def colour(cat, oid, GR, leg=False):
    c = str(cat or "").lower().replace(" ", "_")
    base = next((col for keys, col in PAL if any(k in c for k in keys)), OTHER)
    m = sum(base) / 3; base = tuple(min(1.0, max(0.0, m + SAT * (v - m))) for v in base)      # shading lifts colours towards white
    s = (0.94 + 0.12 * GR.h01(str(oid))) * (0.85 if leg else 1.0)
    return tuple(min(1.0, v * s) for v in base)


def install(GR):
    if getattr(GR, "_other_palette", False):
        return
    oi0 = GR.object_instances

    def oi(o, f, outdoor, L0, cache):
        r = oi0(o, f, outdoor, L0, cache)
        if o.get("kind") == "human" or (o.get("poses") and not L0):
            return r
        col = colour(o.get("category"), o.get("id"), GR)
        if o.get("parts") and hasattr(GR, "PS"):
            legs = []
            for p in o["parts"]:
                n = len(GR.PS.part_prims(p))
                legs += [p.get("m") == "leg"] * n
            if len(legs) == len(r):
                return [(m, M, colour(o.get("category"), o.get("id"), GR, lg)) for (m, M, _), lg in zip(r, legs)]
        return [(m, M, col) for m, M, _ in r]

    sm0 = GR.surface_meshes

    def sm(o, cache):
        out = sm0(o, cache)
        c = str(o.get("category", "")).lower()
        if True:
            col = colour(c, o.get("id"), GR)
            return [(V, F, col) for V, F, _ in out]
        return out

    GR.object_instances = oi; GR.surface_meshes = sm; GR._other_palette = True
