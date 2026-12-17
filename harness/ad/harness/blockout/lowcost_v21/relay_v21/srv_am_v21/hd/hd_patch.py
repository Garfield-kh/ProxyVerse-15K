

import numpy as np

def install(GR):
    if getattr(GR, "_hd_patch", False):
        return

    GR.SURF_SHADE.setdefault("road_marking", GR.SURF_SHADE["marking"])
    orig_oi = GR.object_instances; orig_pc = GR._part_col; big = {}
    BARK = (0.32, 0.27, 0.22)

    def oi(o, f, outdoor, L0, cache):
        if not L0 and o.get("kind") == "human" and o.get("poses"):
            pk = cache.get(("pk", id(o)))
            if pk is None:
                pk = cache[("pk", id(o))] = {int(k) for k in o["poses"]}
            if f in pk:
                return GR.posed_person_parts(o, f)
            if o.get("lparts"):
                o2 = cache.get(("o2", id(o)))
                if o2 is None:
                    o2 = cache[("o2", id(o))] = dict(o, kind="dynamic", poses=None)
                return GR.local_parts(o2, f, False, cache)

            o3 = cache.get(("o3", id(o)))
            if o3 is None:
                o3 = cache[("o3", id(o))] = dict(o, kind="dynamic", poses=None)
            return orig_oi(o3, f, outdoor, L0, cache)
        return orig_oi(o, f, outdoor, L0, cache)

    def role(o):
        k = id(o); r = big.get(k)
        if r is None or r[0] is not o:
            ps = o.get("lparts") or o.get("parts") or []
            boxes = [i for i, p in enumerate(ps) if p.get("shape", "box") == "box"]
            bi = max(boxes, key=lambda i: float(np.prod(ps[i]["size"]))) if boxes else -1
            head = any(p.get("shape") == "ell" for p in ps)
            r = big[k] = (o, ps, bi, head)
        return r

    def pc(o, p, outdoor):
        if p.get("rgb") is not None or not outdoor:
            return orig_pc(o, p, outdoor)
        c = str(o.get("category", "")).lower().replace(" ", ""); h = GR.h01(o["id"]); sh = p.get("shape", "box")
        if "building" in c:
            g = 0.62 + 0.2 * h; return (g, g, g)
        if o.get("kind") == "stuff":
            v = GR.SURF_SHADE.get(c); return GR.SURF_RGB.get(c, (v, v, v)) if v is not None else orig_pc(o, p, outdoor)
        _, ps, bi, head = role(o)
        isbig = any(p is q for q in ps[bi:bi + 1]) if bi >= 0 else False
        if head and o.get("lparts") is not None:
            if sh == "ell":
                return GR.SKIN
            if float(p["center"][2]) < 0:
                return GR.LEGS_L if float(p["center"][1]) < 0 else GR.LEGS_R
            return GR.SHIRTS[int(h * len(GR.SHIRTS))]
        t = GR.template_of(dict(o, kind="static", prim=None), True)
        if t == "car":
            return GR.TYRE if sh == "cyl" else GR.CAR_COLORS[int(h * len(GR.CAR_COLORS))] if isbig else GR.GLASS
        if t == "truck":
            return GR.TYRE if sh == "cyl" else (0.72, 0.72, 0.7) if isbig else GR.CAR_COLORS[int(h * len(GR.CAR_COLORS))]
        if t == "tree":
            if sh == "cyl":
                return BARK
            g = 0.5 + 0.2 * h; return (g, g, g)
        if t == "pole":
            return GR.POLE
        if t == "sign":
            return GR.POLE if sh == "cyl" else (0.9, 0.9, 0.88)
        if t == "light":
            return GR.POLE if sh == "cyl" else (0.2, 0.2, 0.22)
        if t == "cone":
            return (0.85, 0.45, 0.2)
        if t == "bike":
            return GR.TYRE if sh == "cyl" else GR.POLE
        return orig_pc(o, p, outdoor)

    GR.object_instances = oi; GR._part_col = pc; GR._hd_patch = True
