"""astra_lib.misc - fences / facade boards along polylines, small structures, re-grounding, fragment filter, validation.
"""
import copy
import re
import numpy as np

from .common import part, obj, poly_obj, refresh_envelope, obj_zrange, GROUND_CATS, PAINT_CATS

ALLOWED_SHAPES = {"box", "cyl", "tray", "cup", "ell", "cone"}


def board_along_polyline(id, category, pts, zfun, height, thickness=0.12, min_seg=0.3, provenance="fitted"):
    """Thin vertical boards (fence / hoarding / wall panel) along a polyline: one poly footprint per segment,
    thickness >= 0.10 m so it is not a fragment, base = ground under the segment (min of ends), extruded `height` m.
    pts (N,2+); zfun(xy)->z.  Returns list of poly objects.
    Source: nuscenes_scene-0553 add_fences.py / nuscenes_scene-0247 refine_fences.py (fences along measured lines),
    nuscenes_scene-0982 round5_edit.py (worksite hoarding as a thin box), FORMAT.md poly footprint."""
    pts = np.asarray(pts, float)[:, :2]; out = []
    half = max(thickness, 0.10) / 2
    for j, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        d = b - a; L = np.linalg.norm(d)
        if L < min_seg:
            continue
        n = np.array([-d[1], d[0]]) / L * half
        fp = np.array([a + n, b + n, b - n, a - n])
        z = float(np.min(zfun(np.array([a, b, (a + b) / 2]))))
        out.append(poly_obj(f"{id}_{j}", category, fp, z, thickness=0.1, height=height, provenance=provenance))
    return out


def shelter(id, center, length, depth, yaw, zfun, height=2.65, roof_t=0.16, post_d=0.12, back=True, bench=True,
            provenance="fitted"):
    """Open bus shelter / canopy = thin roof slab + two posts + optional back panel and bench (interior open).
    yaw = direction of the long side (from the measured shelter face).  Source: F9 waymo_11392.. build_buildings.py
    (roof L x 1.8 x .16 at z+2.65, posts .12, back panel, bench)."""
    c, s = np.cos(yaw), np.sin(yaw); R = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    u = np.array([c, s]); n = np.array([-s, c]); cx = np.asarray(center, float)[:2]
    z = float(zfun(cx[None])[0])
    ps = [part([*cx, z + height], [length, depth, roof_t], "box", R)]
    for dx in (-length / 2 + 0.15, length / 2 - 0.15):
        p = cx + u * dx - n * (depth / 2 - 0.25)
        ps.append(part([*p, z + height / 2], [post_d, post_d, height], "cyl", axis=2))
    if back:
        p = cx - n * (depth / 2 - 0.1); ps.append(part([*p, z + 1.0], [length - 0.3, 0.08, 1.8], "box", R))
    if bench:
        p = cx - n * (depth / 2 - 0.55); ps.append(part([*p, z + 0.46], [max(0.5, length - 1), 0.38, 0.1], "box", R))
    return obj(id, "canopy", ps, provenance)


def reground(o, zfun, mode="bottom", max_shift=None):
    """Shift a static object vertically so its lowest point sits on zfun(xy) (xy = envelope centre).  Polys: base
    vertices moved.  mode 'bottom' only.  Returns the shift (m) or None when skipped (|shift| > max_shift).
    People / dynamic objects are never moved (R01: fix the ground, not the person - expert workflow 3.2)."""
    if o.get("kind") in ("dynamic", "human"):
        return None
    if "poly" in o:
        p = np.asarray(o["poly"], float)
        z = float(np.median(zfun(p[:, :2])))
        dz = z - p[:, 2].min()
        if max_shift is not None and abs(dz) > max_shift:
            return None
        p[:, 2] += dz; o["poly"] = p.round(5).tolist(); return dz
    lo, _ = obj_zrange(o)
    xy = np.asarray(o["boxes"][0]["center"][:2], float)
    dz = float(zfun(xy[None])[0]) - lo
    if max_shift is not None and abs(dz) > max_shift:
        return None
    for p in o.get("parts") or []:
        p["center"][2] += dz
    for b in o.get("boxes") or []:
        b["center"][2] += dz
    return dz


def _aabb(o):
    bs = o.get("parts") or (o.get("boxes") or [])[:1]
    C = []
    for b in bs:
        R = np.asarray(b.get("R", np.eye(3)), float); h = np.asarray(b["size"], float) / 2
        g = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h
        C.append(g @ R.T + np.asarray(b["center"], float))
    C = np.concatenate(C)
    return C.min(0), C.max(0)


def fragments(objects):
    """Referee fragment definition (sil_check frag / fc_eval): static non-poly objects whose AABB (over parts, else
    boxes[0]) has smallest extent < 0.05 m or volume < 1 L.  Returns list of (id, category, why, extents)."""
    bad = []
    for o in objects:
        if "poly" in o or not o.get("boxes") or o.get("kind") in ("dynamic", "human"):
            continue
        lo, hi = _aabb(o)
        e = np.sort(hi - lo)
        if e[0] < 0.05 or np.prod(e) < 0.001:
            bad.append((o["id"], o.get("category"), "thin" if e[0] < 0.05 else "small", e.round(3).tolist()))
    return bad


def fix_fragments(objects, min_extent=0.10, part_min_vol=0.001, part_min_extent=0.05):
    """Remove sub-litre / < 5 cm parts from multi-part objects (they belong to the parent template), thicken thin single
    boards to min_extent, drop objects that are still fragments.  Returns (objects, log).
    Source: waymo_11392.. ('np.prod(size)>=.001 and min(size)>=.05' template filter), expert workflow 2.5."""
    out, log = [], []
    for o in objects:
        if "poly" in o or o.get("kind") in ("dynamic", "human") or not o.get("boxes"):
            out.append(o); continue
        if o.get("parts") and len(o["parts"]) > 1:
            keep = [p for p in o["parts"] if np.prod(p["size"]) >= part_min_vol and min(p["size"]) >= part_min_extent]
            if keep and len(keep) < len(o["parts"]):
                log.append((o["id"], f"dropped {len(o['parts']) - len(keep)} tiny parts")); o["parts"] = keep; refresh_envelope(o)
        if fragments([o]):
            tgt = o["parts"] if o.get("parts") else o["boxes"][:1]
            if len(tgt) == 1:
                s = np.asarray(tgt[0]["size"], float)
                if np.prod(np.maximum(s, min_extent)) >= 0.001:
                    tgt[0]["size"] = np.maximum(s, min_extent).tolist(); refresh_envelope(o)
                    log.append((o["id"], f"thickened to >= {min_extent} m"))
            if fragments([o]):
                log.append((o["id"], "dropped fragment")); continue
        out.append(o)
    return out, log


def validate(S, auto=None, outdoor=True):
    """FORMAT.md self-check -> list of problems ([] = OK).  Checks: unique ids; kind in static/stuff/dynamic/human;
    boxes have frame/center/size/R (3x3); part shapes allowed, cyl axis 0-2, sizes > 0, finite numbers; polys >= 3
    vertices with xyz and thickness; trees = 1 cyl + 1 ell/cone; with auto: frames, top-level keys and every
    dynamic/human object unchanged.  Source: DS SNIPPETS S1 (waymo_30779.. audit_geometry.py), the expert validate_scene.py."""
    errs = []
    ids = [o.get("id") for o in S.get("objects", [])]
    if len(set(ids)) != len(ids):
        from collections import Counter
        errs.append(("duplicate ids", [k for k, v in Counter(ids).items() if v > 1][:10]))
    for o in S.get("objects", []):
        oid = o.get("id")
        if o.get("kind") not in ("static", "stuff", "dynamic", "human"):
            errs.append((oid, "bad kind", o.get("kind")))
        if "poly" in o:
            p = np.asarray(o["poly"], float)
            if p.ndim != 2 or p.shape[0] < 3 or p.shape[1] != 3 or not np.isfinite(p).all():
                errs.append((oid, "bad poly"))
            if "thickness" not in o:
                errs.append((oid, "poly without thickness"))
            if "height" in o and not (np.isfinite(o["height"]) and o["height"] > 0):
                errs.append((oid, "bad height", o["height"]))
            continue
        bs = o.get("boxes") or []
        if not bs:
            errs.append((oid, "no boxes")); continue
        for b in bs:
            try:
                R = np.asarray(b["R"], float); c = np.asarray(b["center"], float); s = np.asarray(b["size"], float)
                assert R.shape == (3, 3) and c.shape == (3,) and s.shape == (3,) and "frame" in b
                assert np.isfinite(R).all() and np.isfinite(c).all() and np.isfinite(s).all() and (s >= 0).all()
            except Exception:
                errs.append((oid, "bad box")); break
        for p in o.get("parts") or []:
            try:
                R = np.asarray(p["R"], float); s = np.asarray(p["size"], float); c = np.asarray(p["center"], float)
                assert R.shape == (3, 3) and s.shape == (3,) and c.shape == (3,) and (s > 0).all() and np.isfinite(s).all() and np.isfinite(c).all()
                assert p.get("shape", "box") in ALLOWED_SHAPES
                if p.get("shape") == "cyl":
                    assert int(p.get("axis", 2)) in (0, 1, 2)
            except Exception:
                errs.append((oid, "bad part", p.get("shape"))); break
        cat = str(o.get("category", "")).lower()
        if outdoor and re.search(r"(^|\s)(tree|palm tree)$", cat) and o.get("parts"):
            sh = [p.get("shape") for p in o["parts"]]
            if sh.count("cyl") != 1 or sum(s in ("ell", "cone") for s in sh) != 1:
                errs.append((oid, "tree is not 1 trunk + 1 crown", sh))
    if auto is not None:
        a = {o["id"]: o for o in auto["objects"] if o.get("kind") in ("dynamic", "human")}
        b = {o["id"]: o for o in S["objects"] if o.get("kind") in ("dynamic", "human")}
        if a != b:
            errs.append(("dynamic/human objects changed", len(a), len(b)))
        if S.get("frames") != auto.get("frames"):
            errs.append(("frames changed",))
        miss = set(auto) - set(S)
        if miss:
            errs.append(("top-level keys lost", sorted(miss)))
    return errs


def inventory(objects):
    """Counter of categories (+ how many are polys)."""
    from collections import Counter
    return Counter(o.get("category") for o in objects), sum("poly" in o for o in objects)
