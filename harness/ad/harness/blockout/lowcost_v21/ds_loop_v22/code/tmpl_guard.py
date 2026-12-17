#!/usr/bin/env python
"""tmpl_guard.py (R8B scoring): make post_g2.sh's vt_post / ot_post idempotent w.r.t. templates the DS already applied with the
r8b `tmpl` tool (v8b/r8b_tools.py veh / obj). Marked = an object carrying a "vehicle_tmpl" or "obj_tmpl" field (the same fields the
gold replace_vehicles_v* / replace_objects write). Marked objects are taken OUT before vt/ot and put back unchanged afterwards
(at their original list positions), so the DS's template choice is never re-done or overridden; unmarked objects are templated as usual.
  python tmpl_guard.py split   IN.json STRIPPED.json KEPT.json    -> exit 0 and writes both when something is marked;
                                                                     exit 10 (KEPT.json = {"n": 0}, no STRIPPED) when nothing is marked
  python tmpl_guard.py restore PROC.json KEPT.json OUT.json       -> OUT = PROC + kept objects re-inserted (exit 4 on id collision)
Scenes without marks never reach restore, so their post chain stays byte-identical to the earlier one."""
import json, sys
MARKS = ("vehicle_tmpl", "obj_tmpl")


def split(i, s_out, k_out):
    sc = json.load(open(i)); kept = []; rest = []
    for n, o in enumerate(sc["objects"]):
        (kept if any(m in o for m in MARKS) else rest).append((n, o))
    if not kept:
        json.dump({"n": 0, "src": i}, open(k_out, "w")); print("TMPL_GUARD none"); return 10
    sc["objects"] = [o for _, o in rest]
    json.dump(sc, open(s_out, "w")); json.dump({"n": len(kept), "src": i, "kept": [[n, o] for n, o in kept]}, open(k_out, "w"))
    print(f"TMPL_GUARD split kept {len(kept)} marked objects (veh {sum('vehicle_tmpl' in o for _, o in kept)}, obj {sum('obj_tmpl' in o for _, o in kept)}), rest {len(rest)}")
    return 0


def restore(p, k, out):
    sc = json.load(open(p)); K = json.load(open(k))
    if not K.get("n"):
        print("TMPL_GUARD nothing to restore"); return 3
    ids = {o.get("id") for _, o in K["kept"]}; clash = [o.get("id") for o in sc["objects"] if o.get("id") in ids]
    if clash:
        print("TMPL_GUARD id clash", clash[:10]); return 4
    objs = list(sc["objects"])
    for n, o in sorted(K["kept"], key=lambda x: x[0]):
        objs.insert(min(n, len(objs)), o)
    sc["objects"] = objs; sc.setdefault("converted_from", {})["tmpl_guard"] = f"{K['n']} DS-templated objects kept as the DS made them"
    json.dump(sc, open(out, "w")); print(f"TMPL_GUARD restored {K['n']} -> {len(objs)} objects"); return 0


if __name__ == "__main__":
    c = sys.argv[1]
    sys.exit(split(*sys.argv[2:5]) if c == "split" else restore(*sys.argv[2:5]))
