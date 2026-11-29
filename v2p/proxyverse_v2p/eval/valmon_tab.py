#!/usr/bin/env python3
"""rows for the ONE validation table of a run (long format). Reference = automated scenes, validation only, NOT citable.
usage: python -B scripts/valmon_tab.py <step> <set> <thr> <scorer eval dir>      -> kind scene_iou : m1..m6 = P, R, F1 at IoU 0.25 | recall <=2 m | recall <=1 m | F1 at IoU 0.5 (A_all row only)
       python -B scripts/valmon_tab.py <step> <set> mix <valmix json>            -> kind label_dist: m1..m6 = recall, precision at centre distance <=1 m | <=2 m | <= max(1 m, half the longer side)
columns: time step set thr kind class n_gt n_pred m1 m2 m3 m4 m5 m6"""
import json, os, sys, time
s, n, t, d = sys.argv[1:5]; now = time.strftime("%m-%d %H:%M"); f = lambda x: "nan" if x is None else f"{x:.4f}"
if t != "mix":
    S = json.load(open(os.path.join(d, "summary.json")))["summary"]
    for g in sorted(S):
        if not g.startswith("pred|merged|") or g.split("|")[2] not in ("A", "B1", "B2") or (g.split("|")[2] == "A") != g.endswith("|all") or (g.split("|")[2] != "A" and not g.endswith("|area25")): continue
        v = S[g]
        if g.split("|")[2] == "A":
            T = v["total"]; m = T["iou0.25"]
            print("\t".join([now, str(int(s)), n, t, "scene_iou", "A_all", str(m["gt"]), str(m["pred"]), f(m["P"]), f(m["R"]), f(m["F1"]), "nan", "nan", f(T["iou0.5"]["F1"])]))
        for c, pc in v["per_class"].items():
            m = pc["iou0.25"]
            if not m["gt"] and not m["pred"]: continue
            print("\t".join([now, str(int(s)), n, t, "scene_iou", c, str(m["gt"]), str(m["pred"]), f(m["P"]), f(m["R"]), f(m["F1"]), f(pc.get("dist2", {}).get("R")), f(pc.get("dist1", {}).get("R")), "nan"]))
else:
    o = json.load(open(d)); cls = o["cls"]; T = o["tables"]
    for thr in sorted(set(k.split("|")[0] for k in T), key=float):
        for c, cn in enumerate(cls):
            a = T[f"{thr}|half"][c]
            if not a[0] and not a[1]: continue
            cells = []
            for tl in ("1.0", "2.0", "half"):
                v = T[f"{thr}|{tl}"][c]; cells += [f(v[2] / max(v[0], 1)), f(v[2] / max(v[1], 1))]
            print("\t".join([now, str(int(s)), n, thr, "label_dist", cn, str(int(a[0])), str(int(a[1]))] + cells))
