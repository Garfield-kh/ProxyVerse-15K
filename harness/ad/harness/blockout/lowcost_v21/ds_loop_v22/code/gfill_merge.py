#!/usr/bin/env python
"""gfill_merge.py (R8B): apply the ground_fill layer to a post-processed DS scene with merge_gold3 semantics.
layer = ground_fill's own record (DIR/fill.json): added = its gfill_ pieces, changed = changed_base_ids (moved marks / shifted islands; the
changed objects are taken from scene_filled by position, base objects come first there).  Applied onto FINAL (the BASE after vt/ot/tmpl_guard):
a changed id that FINAL also changed differently = conflict -> FINAL's version kept (listed).  Added pieces whose id already exists in FINAL
(DS arms that ran ground_fill themselves already have gfill_0000..) are renamed gfill_g2_NNNN.  Ground polygons are not overlap-checked
(same as merge_gold3)."""
import argparse, json, copy
ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--gf"); ap.add_argument("--fill"); ap.add_argument("--final"); ap.add_argument("--out")
a = ap.parse_args()
base, gf, fill, fin = (json.load(open(p)) for p in (a.base, a.gf, a.fill, a.final))
nb = len(base["objects"]); assert len(gf["objects"]) == nb + len(fill["objects"]), "scene_filled != base + pieces"
bi = {}
for o in base["objects"]:
    bi.setdefault(o.get("id"), o)
ch = set(fill.get("changed_base_ids") or {})
changed = {}
for o_b, o_g in zip(base["objects"], gf["objects"][:nb]):
    i = o_b.get("id")
    if i in ch and o_g != o_b and i not in changed:
        changed[i] = o_g
conf, app, objs = [], 0, []
for o in fin["objects"]:
    i = o.get("id")
    if i in changed:
        if o == bi[i]:
            objs.append(changed[i]); app += 1
        else:
            objs.append(o); conf.append(i)
    else:
        objs.append(o)
fids = {o.get("id") for o in fin["objects"]}
miss = [i for i in changed if i not in fids]
ren = {}; n = 0
for p in fill["objects"]:
    p = copy.deepcopy(p)
    if p["id"] in fids:
        while f"gfill_g2_{n:04d}" in fids:
            n += 1
        ren[p["id"]] = f"gfill_g2_{n:04d}"; p["id"] = ren[p["id"]]; n += 1
    fids.add(p["id"]); objs.append(p)
fin["objects"] = objs
cf = dict(fin.get("converted_from") or {}); cf["gfill_merge"] = f"ground_fill layer {a.gf} (base {a.base})"; fin["converted_from"] = cf
json.dump(fin, open(a.out, "w"))
print(json.dumps(dict(changed=len(changed), applied=app, n_conflict=len(conf), conflict=conf[:50], missing_in_final=len(miss), added=len(fill["objects"]),
                      renamed=len(ren), rename_sample=dict(list(ren.items())[:5]))))
