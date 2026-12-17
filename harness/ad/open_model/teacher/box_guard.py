#!/usr/bin/env python
"""box_guard (box schema check D_BOXSCHEMA): every entry of objects[i]["boxes"] must have center = 3 numbers, size = 3 numbers
and R = 3x3 numbers. The DeepSeek agent sometimes writes the box of a multi-part object (e.g. a tree with trunk + crown parts) as
the list of its sub-box centers / sizes ([[c1], [c2], ...] or flattened [x1, y1, z1, x2, ...]); downstream code assumes 3-vectors
and crashes (regression check R19, object-template collection, ground lanes).
Fix (deterministic, production rule): the box becomes the axis-aligned union of the listed sub-boxes (center +- size / 2); when the
sizes cannot be paired with the centers, the union of the object's part boxes; R is kept when it is 3x3, else identity. A box that
cannot be fixed is dropped, and an object left without boxes and without other geometry (parts / poly / mesh) is dropped.
Well-formed boxes and all other fields stay as they are.
  python box_guard.py check SCENE              -> prints the number of malformed boxes
  python box_guard.py fix SCENE OUT REPORT     -> writes OUT (always) and REPORT (json)
Used by teacher_run.py at the end of every round and by full_sample.sh after the scene-building run."""
import json, sys

GEOM = ("parts", "poly", "mesh", "verts", "tris")
I3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def _v3(v):
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(_num(x) for x in v)


def _m3(m):
    return isinstance(m, (list, tuple)) and len(m) == 3 and all(_v3(r) for r in m)


def ok_box(b):
    return isinstance(b, dict) and _v3(b.get("center")) and _v3(b.get("size")) and _m3(b.get("R"))


def _rows(v):
    """[[x,y,z], ...] or flat [x,y,z,x,y,z,...] -> list of 3-vectors, else None"""
    if not isinstance(v, (list, tuple)) or not v:
        return None
    if all(_v3(r) for r in v):
        return [list(map(float, r)) for r in v]
    if all(_num(x) for x in v) and len(v) % 3 == 0:
        return [list(map(float, v[i:i + 3])) for i in range(0, len(v), 3)]
    return None


def _union(C, S):
    lo = [min(c[i] - s[i] / 2 for c, s in zip(C, S)) for i in range(3)]
    hi = [max(c[i] + s[i] / 2 for c, s in zip(C, S)) for i in range(3)]
    return [(a + b) / 2 for a, b in zip(lo, hi)], [b - a for a, b in zip(lo, hi)]


def fix_box(b, o):
    b = b if isinstance(b, dict) else {}
    C, S = _rows(b.get("center")), _rows(b.get("size"))
    if C and S and len(S) != len(C):
        S = S[:1] * len(C) if len(S) == 1 else None
    if not (C and S):
        ps = [p for p in (o.get("parts") or []) if isinstance(p, dict) and _v3(p.get("center")) and _v3(p.get("size"))]
        if not ps:
            return None
        C = [p["center"] for p in ps]; S = [p["size"] for p in ps]
    nb = dict(b); nb["center"], nb["size"] = _union(C, S)
    if not _m3(b.get("R")):
        nb["R"] = [r[:] for r in I3]
    return nb


def guard(scene):
    rep = dict(n_bad=0, n_repaired=0, n_dropped_boxes=0, n_dropped_objects=0, objects=[])
    keep = []
    for o in scene.get("objects") or []:
        bs = o.get("boxes")
        if not isinstance(bs, list) or all(ok_box(b) for b in bs):
            keep.append(o); continue
        new = []
        for i, b in enumerate(bs):
            if ok_box(b):
                new.append(b); continue
            rep["n_bad"] += 1; nb = fix_box(b, o)
            if nb is None:
                rep["n_dropped_boxes"] += 1; rep["objects"].append(dict(id=o.get("id"), box=i, action="box_dropped")); continue
            rep["n_repaired"] += 1; new.append(nb)
            rep["objects"].append(dict(id=o.get("id"), box=i, action="repaired", center=nb["center"], size=nb["size"]))
        o["boxes"] = new
        if not new and not any(o.get(k) for k in GEOM):
            rep["n_dropped_objects"] += 1; rep["objects"].append(dict(id=o.get("id"), action="object_dropped")); continue
        keep.append(o)
    if "objects" in scene:
        scene["objects"] = keep
    rep["changed"] = rep["n_bad"] > 0
    return rep


def main():
    mode, p = sys.argv[1], sys.argv[2]; sc = json.load(open(p))
    if mode == "check":
        print(sum(1 for o in sc.get("objects") or [] for b in (o.get("boxes") or []) if not ok_box(b))); return
    out, rp = sys.argv[3], sys.argv[4]; r = guard(sc); r["scene"] = p
    json.dump(sc, open(out, "w")); json.dump(r, open(rp, "w"), indent=1)
    print(f"BOXSCHEMA bad={r['n_bad']} repaired={r['n_repaired']} dropped_boxes={r['n_dropped_boxes']} dropped_objects={r['n_dropped_objects']}")


if __name__ == "__main__":
    main()
