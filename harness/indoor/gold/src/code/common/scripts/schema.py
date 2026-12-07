

PART_SHAPES = ("box", "cyl", "tray", "cup", "ell", "cone")
POLY_CATEGORIES = ("road", "drivable_area", "lane", "sidewalk", "walkway", "path", "carpark", "parking", "crosswalk",
                   "ped_crossing", "marking", "curb", "ground", "terrain", "grass", "water", "building", "window")

def validate(sc):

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
