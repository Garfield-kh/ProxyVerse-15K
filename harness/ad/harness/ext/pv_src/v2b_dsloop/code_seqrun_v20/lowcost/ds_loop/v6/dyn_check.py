#!/usr/bin/env python
"""dyn_check.py (ds_loop v6, dyn guard): DYNAMIC objects (vehicles, people) must be exactly those of the start scene.

Vehicles and people come from the start init (vehicle detections / GT boxes, ad_smpl people); the model must not add or delete
them.  Only ADD / DELETE is checked (positions, sizes and parts are not).

  dynamic = category in DYN_CATS (car / truck / bus / van / trailer / vehicle / motorcycle / bicycle / person / pedestrian /
            cyclist / rider ..., matched case-insensitively after '_'/'-' -> ' '), whatever the object's "kind" field says
            (nuScenes parked cars are kind=static but still come from the init).
  matching: by object id first; then each unmatched start object is paired with the nearest unmatched delivered object of the
            same class (vehicle / person) whose mean box centre is < RENAME_M (15 m) away: REPLACED (re-id'd / rebuilt; listed and
            counted on the `DYN_REPLACED k` line, NOT in DYN_DIFF, since positions are not checked).
  DYN_DIFF = missing start objects + new dynamic objects left after that pairing (= per-class count change when all pair up).

  python dyn_check.py [scene.json] [--start START_SCENE] [--json]     table; LAST line `DYN_DIFF N`
START_SCENE default: scene_auto.json next to scene.json (the run's work dir copy of the start init).
Calibration: nuscenes_scene-0982 R5A delivery vs its start -> 3 missing cars (DYN_DIFF 3); R1B -> 0."""
import json, os, re, sys

VEH = {"car", "truck", "bus", "van", "trailer", "vehicle", "motorcycle", "motorbike", "bicycle", "bike", "scooter", "suv", "pickup",
       "construction vehicle", "emergency vehicle", "police car", "ambulance", "taxi", "tram", "train", "other vehicle"}
PER = {"person", "pedestrian", "cyclist", "rider", "motorcyclist", "bicyclist", "human", "people", "child", "adult", "smpl"}
DYN_CATS = VEH | PER
RENAME_M = 15.0   # m; 0982 R5A rebuilt cars sit 4.7 / 5.8 m from the start cars they replace


def _norm(c):
    return re.sub(r"[_\-]+", " ", str(c or "")).strip().lower()


def dyn_class(c):
    c = _norm(c)
    return "vehicle" if c in VEH else ("person" if c in PER else None)


def _centre(o):
    P = [b.get("center") for b in o.get("boxes", []) if b.get("center")] or [p.get("center") for p in o.get("parts", []) if p.get("center")]
    if not P and o.get("center"):
        P = [o["center"]]
    if not P:
        return None
    return [sum(p[i] for p in P) / len(P) for i in range(3)]


def dyn_objects(scene):
    out = {}
    for k, o in enumerate(scene.get("objects", [])):
        c = dyn_class(o.get("category"))
        if c:
            out[str(o.get("id", f"#{k}"))] = dict(cat=_norm(o.get("category")), cls=c, ctr=_centre(o))
    return out


def compare(scene, start):
    A, B = dyn_objects(start), dyn_objects(scene)
    miss = [i for i in A if i not in B]; new = [i for i in B if i not in A]
    renamed = []
    for i in list(miss):
        a = A[i]
        if a["ctr"] is None:
            continue
        best = None
        for j in new:
            b = B[j]
            if b["cls"] != a["cls"] or b["ctr"] is None:
                continue
            d = sum((a["ctr"][q] - b["ctr"][q]) ** 2 for q in range(3)) ** 0.5
            if d < RENAME_M and (best is None or d < best[0]):
                best = (d, j)
        if best:
            renamed.append((i, best[1], round(best[0], 2))); miss.remove(i); new.remove(best[1])
    cnt = {}
    for d, s in ((A, 0), (B, 1)):
        for v in d.values():
            cnt.setdefault(v["cat"], [0, 0])[s] += 1
    return dict(start=len(A), now=len(B), missing=[dict(id=i, **A[i]) for i in miss], new=[dict(id=j, **B[j]) for j in new],
                renamed=renamed, counts=cnt, diff=len(miss) + len(new))


def main(argv):
    as_json = "--json" in argv
    argv = [a for a in argv if a != "--json"]
    start = None
    if "--start" in argv:
        k = argv.index("--start"); start = argv[k + 1]; del argv[k:k + 2]
    path = argv[0] if argv else "scene.json"
    if start is None:
        start = os.path.join(os.path.dirname(os.path.abspath(path)), "scene_auto.json")
    if not os.path.exists(start):
        print(f"dyn_check: start scene {start} not found - skipped"); print("DYN_REPLACED 0"); print("DYN_DIFF 0"); return 0
    r = compare(json.load(open(path)), json.load(open(start)))
    print(f"dyn_check: dynamic objects (vehicles / people) start {r['start']} -> now {r['now']}; vehicles and people come from the start "
          "init and must not be added or deleted (positions / sizes are not checked here)")
    print("  per category (start -> now): " + ", ".join(f"{c} {a}->{b}" for c, (a, b) in sorted(r["counts"].items())))
    for m in r["missing"]:
        print(f"  MISSING {m['cat']:12s} {m['id'][:48]:48s} at " + (" ".join(f"{x:.1f}" for x in m["ctr"]) if m["ctr"] else "?"))
    for m in r["new"]:
        print(f"  NEW     {m['cat']:12s} {m['id'][:48]:48s} at " + (" ".join(f"{x:.1f}" for x in m["ctr"]) if m["ctr"] else "?"))
    for a, b, d in r["renamed"]:
        print(f"  REPLACED {a[:44]} -> {b[:30]} ({d} m; start object deleted and re-made - keep the start entry instead)")
    if r["diff"] or r["renamed"]:
        print("  fix: restore every MISSING object from the start scene unchanged (copy its entry from scene_auto.json), delete every NEW "
              "vehicle / person you added; keep the start ids")
    if as_json:
        print(json.dumps(r))
    print(f"DYN_REPLACED {len(r['renamed'])}")
    print(f"DYN_DIFF {r['diff']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
