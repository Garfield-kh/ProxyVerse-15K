"""Gold side table of oriented boxes for the driving test set (gold_oriented_boxes.tsv, distributed with the dataset). Every row whose
method starts with "rule" is applied, for every kind. apply(scene, seg, scene_sha1, tsv) replaces, IN PLACE in the loaded scene
dict, boxes[0] of every gold object with kind == static and method == rule by the side table's oriented box
(center, size [L, W, H], R = Rz(yaw_deg_mod180)); the original first box is kept in "box0_orig". Everything else is untouched.
Checks: the table's gold_scene_sha1 for the segment must equal the sha1 of the scene file actually read; every static/rule row
must find its object id in the scene and every kind == static scene object must have a row (missing key -> KeyError)."""
import csv, math
_CACHE = {}


def _load(tsv):
    if tsv not in _CACHE:
        d = {}
        for r in csv.DictReader(open(tsv), delimiter="\t"):
            d.setdefault(r["seg"], []).append(r)
        _CACHE[tsv] = d
    return _CACHE[tsv]


def apply(scene, seg, scene_sha1, tsv):
    T = _load(tsv)
    if seg not in T:
        raise KeyError(f"segment {seg} not in {tsv}")
    rows = T[seg]
    shas = {r["gold_scene_sha1"] for r in rows}
    assert shas == {scene_sha1}, ("gold_scene_sha1 mismatch", seg, shas, scene_sha1)
    by = {}
    for r in rows:
        assert r["obj_id"] not in by, ("duplicate obj_id", seg, r["obj_id"])
        by[r["obj_id"]] = r
    st = dict(n_objects=len(scene["objects"]), n_rows=len(rows), n_replaced=0, n_static_other_method=0)
    seen = set()
    for o in scene["objects"]:
        oid = str(o.get("id"))
        if oid not in by:
            if o.get("kind") == "static":      # the side table lists every kind == static object
                raise KeyError(f"{seg}: static scene object {oid} has no row in the side table")
            continue
        r = by[oid]; seen.add(oid)
        if not r["method"].startswith("rule"):
            st["n_static_other_method"] += 1; continue
        st["by_method"] = st.get("by_method", {}); st["by_method"][r["method"]] = st["by_method"].get(r["method"], 0) + 1
        st["by_kind"] = st.get("by_kind", {}); st["by_kind"][r["kind"]] = st["by_kind"].get(r["kind"], 0) + 1
        b = (o.get("boxes") or [None])[0]
        assert b is not None, ("static/rule object without boxes", seg, oid)
        y = math.radians(float(r["yaw_deg_mod180"])); c, s = math.cos(y), math.sin(y)
        o["box0_orig"] = dict(b)
        nb = dict(b); nb.update(center=[float(r["center_x"]), float(r["center_y"]), float(r["center_z"])],
                                size=[float(r["L"]), float(r["W"]), float(r["H"])], R=[[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
                                src="oriented side table")
        o["boxes"] = [nb] + list(o["boxes"][1:])
        st["n_replaced"] += 1
    missing = [k for k, r in by.items() if k not in seen and r["method"].startswith("rule")]
    if missing:
        raise KeyError(f"{seg}: side-table static/rule rows without a scene object: {missing[:5]}")
    return st
